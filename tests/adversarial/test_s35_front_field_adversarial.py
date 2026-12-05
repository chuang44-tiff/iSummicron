"""s35 Tier A adversarial, field lens: field dependence survives and extends
to the front of focus.

Claims probed (locked-spec-s35.md §1 E4/E5/E10, §3 A5; CLAUDE.md "Field
dependence is the product"):

1. Per (signed depth node, radial bin, wedge) the front pass uses the traced
   front kernel the spec names: ``kernels_front[ri, k]`` in file order, all
   12 radial bins, all 8 wedges, ``rot_deg = -(theta_a + 90 deg)`` unchanged,
   and the kernel arrives as-is (no crop to the back box, no clip, smoothing,
   mirroring or zeroed tail; only the documented pix_scale zoom).
2. The rendered frame equals an INDEPENDENT expectation (``front_expect``
   formulas, ``np.load`` file order, per-pixel radial bracket and per-pixel
   wedge), for dense light sets that cover every radial bin, every wedge,
   corner lights (radial_frac > 0.9) and lights on wedge boundaries, at depths
   that together touch every traced front node and every traced back node.
   Each discriminating comparison is also run against planted mutant
   expectations (radial bins reversed, wedge index shifted, rot_deg sign
   flipped, front kernel mirrored, back kernel reused for a front node), which
   must miss, so the check is proven able to fail.
3. Tail direction. Kernels are stored with OUTWARD toward decreasing row
   (``ray_kernel.OUTWARD_ROW_SIGN``, the builder's convention for back AND
   front nodes). A front comet stored pointing inward must render inward at
   every wedge, corners included, while a back comet stored outward renders
   outward; a front comet stored outward renders outward (the renderer never
   flips or mirrors a front kernel to fake the pupil inversion: the direction
   comes from the trace only). Which way the REAL traced front tails point is
   a property of the v2 tensors and is measured in the adversarial report,
   not here (those files live under ``runs/``).

Self-contained: every tensor is a small synthetic schema-2.0 file in
``tmp_path`` (R = 12 radial bins, D = 11 back nodes in a 61 px box, F = 12
FH2 front nodes in a 183 px box); nothing under ``runs/`` is read. Renders
call ``convolve.render`` with ``front_focus=True`` and an explicit float64
front mask (the pipeline's own interface into the front pass); bright pass
off (``bright_thresh`` default 1e9) so the output is linear in the image.
"""
from __future__ import annotations

import functools

import numpy as np
import pytest
from scipy.ndimage import rotate as sp_rotate
from scipy.signal import fftconvolve

from summicron.psf_model import ray_kernel as rk
from summicron.render import convolve
from summicron.render.convolve import load_tensor
from tests.fixtures import front_expect as fx
from tests.fixtures.synthetic_tensor_v2 import make_synthetic_v1_dict

R = 12
D = 11
FH2 = (0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0)
F = len(FH2)
HB = 61                  # back box (the loader never pins the back box)
HF = 183                 # front box (MIN_FRONT_BOX_V2)
FOCUS = 0.7
OUT = rk.OUTWARD_ROW_SIGN
H, W = 160, 208          # 4:3-ish frame
PS = 0.5                 # pix_scale: corpus_ref_long_edge = 2 * W
REF = int(round(W / PS))
N_ANG = 8


# ---------------------------------------------------------------------------
# synthetic kernels: "comets" (core + lobe), unique per (r, node)
# ---------------------------------------------------------------------------

def _gauss(n: int, cy: float, cx: float, s: float) -> np.ndarray:
    yy, xx = np.mgrid[0:n, 0:n].astype(np.float64)
    return np.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2.0 * s * s))


def _comet(n: int, L: float, direction: int, tx: float, s_core: float,
           s_tail: float, wt: float) -> np.ndarray:
    """Core at the box centre plus a lobe ``L`` px along the stored radial
    axis: ``direction=+1`` outward (row = c + OUT*L), ``-1`` inward."""
    c = n // 2
    g = _gauss(n, c, c, s_core) + wt * _gauss(
        n, c + direction * OUT * L, c + tx, s_tail)
    return g / g.sum()


def _back_kernels() -> np.ndarray:
    k = np.zeros((R, D, HB, HB), dtype=np.float64)
    c = HB // 2
    k[:, 0, c, c] = 1.0
    for r in range(R):
        for d in range(1, D):
            k[r, d] = _comet(HB, L=10 + (d % 5) + (r % 4), direction=+1,
                             tx=((r + d) % 3) - 1, s_core=2.0 + 0.05 * d,
                             s_tail=2.2 + 0.04 * r, wt=0.9)
    return k.astype(np.float32)


def _front_kernels(direction: int) -> np.ndarray:
    kf = np.zeros((R, F, HF, HF), dtype=np.float64)
    for r in range(R):
        for k in range(F):
            kf[r, k] = _comet(HF, L=12 + (k % 6) + (r % 5), direction=direction,
                              tx=((k + 2 * r) % 5) - 2, s_core=2.1 + 0.03 * k,
                              s_tail=2.0 + 0.07 * k + 0.02 * r, wt=1.0)
    return kf.astype(np.float32)


@functools.lru_cache(maxsize=4)
def _v2_items(front_direction: int) -> tuple:
    base = make_synthetic_v1_dict(R=R, H=HB)
    base["kernels"] = _back_kernels()
    base["corpus_ref_long_edge"] = np.int64(REF)
    d = rk.assemble_front_block(
        base, _front_kernels(front_direction), np.asarray(FH2, dtype=np.float64),
        front_transmission=np.full((R, F), 0.98),
        front_transmission_nominal_disc=np.ones((R, F)),
        front_pixel_pitch_um=np.full((R, F), 0.8),
        front_build=np.array("optiland 0.6.3 seed=24 rays_grid=1600 git=adv35f"),
    )
    return tuple(d.items())


@pytest.fixture(scope="module")
def tensors(tmp_path_factory):
    """{'in': path, 'out': path}: front comets stored inward / outward."""
    root = tmp_path_factory.mktemp("s35_field")
    paths = {}
    for name, direc in (("in", -1), ("out", +1)):
        p = root / f"v2_{name}.npz"
        np.savez(str(p), **dict(_v2_items(direc)))
        paths[name] = p
    return paths


def _raw(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: np.array(z[k]) for k in z.files}


# ---------------------------------------------------------------------------
# geometry (independent of the renderer)
# ---------------------------------------------------------------------------

RADIAL, WEDGE, MAXR = fx.radial_and_wedge(H, W)
CY, CX = (H - 1) / 2.0, (W - 1) / 2.0


def _rc(raw) -> np.ndarray:
    return fx.r_centers(raw["radial_edges"])


def _basis(rc) -> np.ndarray:
    """(R, H, W) two-tap linear radial bracket, end-clamped (independent)."""
    rcf = np.asarray(rc, dtype=np.float32)
    rf = RADIAL.astype(np.float32)
    Nr = rcf.shape[0]
    lo = np.clip(np.searchsorted(rcf, rf, side="right") - 1, 0, Nr - 2)
    hi = lo + 1
    span = rcf[hi] - rcf[lo]
    t = np.clip((rf - rcf[lo]) / span, 0.0, 1.0).astype(np.float32)
    b = np.zeros((Nr, H, W), dtype=np.float32)
    yy, xx = np.indices((H, W))
    b[lo, yy, xx] += (1.0 - t)
    b[hi, yy, xx] += t
    return b


def _light_at(rf: float, theta: float) -> tuple[int, int] | None:
    y = int(round(CY + rf * MAXR * np.sin(theta)))
    x = int(round(CX + rf * MAXR * np.cos(theta)))
    if 1 <= y < H - 1 and 1 <= x < W - 1:
        return y, x
    return None


def _wedge_centre(a: int) -> float:
    return (a + 0.5) * (2 * np.pi / N_ANG) - np.pi


def _dense_lights(rc) -> list[tuple[int, int]]:
    """Every radial bin centre at every reachable wedge centre, corner lights
    (radial_frac 0.92 / 0.97 on the frame diagonals) and lights ON the wedge
    boundaries (theta = multiples of 45 deg)."""
    pts = set()
    for ri in range(R):
        for a in range(N_ANG):
            p = _light_at(float(rc[ri]), _wedge_centre(a))
            if p is not None:
                pts.add(p)
    diag = np.arctan2(CY, CX)
    for th in (diag, np.pi - diag, -diag, -np.pi + diag):
        for rf in (0.8787, 0.92, 0.97):
            p = _light_at(rf, th)
            assert p is not None
            pts.add(p)
    for b in range(N_ANG):
        th = -np.pi + b * (2 * np.pi / N_ANG)
        for rf in (0.33, 0.55):
            p = _light_at(rf, th)
            if p is not None:
                pts.add(p)
    return sorted(pts)


def _image(lights) -> np.ndarray:
    img = np.zeros((H, W, 3), dtype=np.float32)
    for (y, x) in lights:
        img[y, x] = 1.0          # sRGB 1.0 == linear 1.0
    return img


# ---------------------------------------------------------------------------
# renderer call (front pass interface) and independent expectation
# ---------------------------------------------------------------------------

def _render(path, lights, z: float, *, front: bool, occlusion: str = "off"):
    t = load_tensor(path)
    img = _image(lights)
    depth = np.full((H, W), np.float32(z), dtype=np.float32)
    mask = np.full((H, W), bool(front))
    _u8, lin = convolve.render(
        img, t, depth_m=depth, hdr_source="none", front_focus=True,
        front_mask=mask, occlusion_compositing=occlusion,
    )
    return np.asarray(lin, dtype=np.float64)


def _rot_mut(k2d, a):
    """rot_deg sign flipped (the mutant the quirk-keeping rule forbids)."""
    r = sp_rotate(np.asarray(k2d, np.float32), -fx.rot_deg_for_wedge(a),
                  reshape=False, order=1)
    r = np.maximum(r, 0.0)
    return r / (r.sum() + 1e-12)


def _expect_gather(img1, rows, provider, *, box, rc, wedge=None,
                   rotate=fx.rotate_renorm, ri_map=None):
    """Independent Tier A gather of the single-channel linear image ``img1``.

    ``rows`` = [(weight, row)], row None = the focus delta. Per row: for every
    radial bin ri and wedge a, conv(mirror-padded img, rot_a(zoom(K[ri])))
    weighted by the per-pixel bracket * [wedge == a], divided by the summed
    weights; the renderer's < 0.01 skips are reproduced.
    """
    wedge = WEDGE if wedge is None else wedge
    K = max(3, int(round(box * PS)) | 1) if PS < 0.95 else box
    pad = K // 2
    imgp = np.pad(img1, pad, mode="reflect")
    basis = _basis(rc)
    out = np.zeros((H, W), dtype=np.float64)
    for w_row, row in rows:
        if w_row < 0.01:
            continue
        if row is None:
            out += w_row * img1
            continue
        acc = np.zeros((H, W), dtype=np.float64)
        wsum = np.zeros((H, W), dtype=np.float64)
        for ri in range(R):
            bw = basis[ri]
            if bw.max() < 0.01:
                continue
            src = ri if ri_map is None else ri_map(ri)
            base = fx.scaled_kernel(provider(row, src), K, PS, box)
            if base.max() > 0.5 * base.sum():
                conv = fftconvolve(imgp, base, mode="same")[pad:pad + H, pad:pad + W]
                acc += bw * conv
                wsum += bw
                continue
            for a in range(N_ANG):
                wa = bw * (wedge == a)
                if wa.max() < 0.01:
                    continue
                rot = rotate(base, a)
                conv = fftconvolve(imgp, rot, mode="same")[pad:pad + H, pad:pad + W]
                acc += wa * conv
                wsum += wa
        out += w_row * acc / np.maximum(wsum, 1e-8)
    return out


def _front_rows(raw, z: float):
    odw = np.concatenate(([FOCUS], raw["front_object_distances_m"])).astype(np.float32)
    rows = fx.pou_weights(-np.float32(z), -odw)
    return [(w, None if j == 0 else j - 1) for (j, w) in rows]


def _back_rows(raw, z: float):
    od = raw["object_distances_m"].astype(np.float32)
    rows = fx.pou_weights(np.float32(z), od)
    return [(w, None if j == 0 else j) for (j, w) in rows]


def _fit_alpha(lin1, img1, g):
    """out = alpha*img + (1-alpha)*G; least-squares alpha, residual."""
    a_vec = (img1 - g).ravel()
    b_vec = (lin1 - g).ravel()
    alpha = float(a_vec @ b_vec / max(float(a_vec @ a_vec), 1e-30))
    resid = lin1 - (alpha * img1 + (1.0 - alpha) * g)
    return alpha, resid


def _check(lin, img1, g, *, tol_rel=2e-5):
    """Rendered linear (H, W, 3) equals the expectation within FFT round-off."""
    # white lights: the three channels carry the same signal
    assert np.max(np.abs(lin[..., 0] - lin[..., 1])) <= 1e-6
    assert np.max(np.abs(lin[..., 0] - lin[..., 2])) <= 1e-6
    alpha, resid = _fit_alpha(lin[..., 0], img1, g)
    assert -1e-6 <= alpha < 1.0
    scale = max(float(np.max(np.abs(lin[..., 0]))), 1e-12)
    err = float(np.max(np.abs(resid))) / scale
    assert err <= tol_rel, f"max rel err {err:.3e} (alpha {alpha:.4f})"
    return alpha, err


def _miss(lin, img1, g_mut, *, factor=50.0, tol_rel=2e-5):
    alpha, resid = _fit_alpha(lin[..., 0], img1, g_mut)
    scale = max(float(np.max(np.abs(lin[..., 0]))), 1e-12)
    err = float(np.max(np.abs(resid))) / scale
    assert err > factor * tol_rel, (
        f"mutant expectation matched the render (err {err:.3e}); the check "
        f"cannot tell the planted defect apart")
    return err


def _mid(grid, d):
    """Midpoint (in the partition coordinate) between grid[d] and grid[d+1]."""
    return 0.5 * (float(grid[d]) + float(grid[d + 1]))


# ---------------------------------------------------------------------------
# 1. structural spy: which kernel reaches _apply_kernel, which rotations
# ---------------------------------------------------------------------------

def test_front_pass_feeds_every_traced_front_kernel_as_is_all_bins_all_wedges(
        tensors, monkeypatch):
    """Every active front row j reaches _apply_kernel TWICE per radial bin
    (W2, RULINGS 2026-11-19: the front pass applies each traced front kernel
    twice — the colour scatter and the coverage scatter, locked-spec-s35-
    composite.md §2.3 / OB-5); since B4 (V2c, RULINGS 2026-11-20) it applies
    it FOUR times: colour, coverage, inpaint colour and inpaint coverage
    (OB-1 ii, the same FRONT kernel). ALL 12 radial bins x 4 applications
    per row, so 4 x 3R = 144 non-delta applications over the 3 active
    rows. In ALL FOUR calls each kernel equals the zoomed
    ``kernels_front[ri, j-1]`` of the FILE (no crop to the back box, clip,
    smoothing, mirror or reuse), and each call rotates at the wedge angles
    -(theta_a + 90 deg) of the wedges that bin covers and nothing else — a
    mutant feeding a different or modified kernel to either call fails."""
    raw = _raw(tensors["in"])
    rc = _rc(raw)
    Kf = max(3, int(round(HF * PS)) | 1)
    calls = []          # (kernel_base copy)
    rots = []           # angles passed to ndimage_rotate during front calls
    real_apply = convolve._apply_kernel
    real_rot = convolve.ndimage_rotate
    state = {"front": False}

    def spy_apply(kernel_base, *a, **kw):
        if kernel_base.shape == (Kf, Kf):
            state["front"] = True
            calls.append((np.array(kernel_base, copy=True), len(rots)))
        try:
            return real_apply(kernel_base, *a, **kw)
        finally:
            state["front"] = False

    def spy_rot(arr, angle, *a, **kw):
        if state["front"]:
            rots.append(float(angle))
        return real_rot(arr, angle, *a, **kw)

    monkeypatch.setattr(convolve, "_apply_kernel", spy_apply)
    monkeypatch.setattr(convolve, "ndimage_rotate", spy_rot)
    # depth between f6 and f7 -> rows f5, f6, f7 (1-based 6, 7, 8 in w_f)
    odw = np.concatenate(([FOCUS], raw["front_object_distances_m"]))
    z = -_mid(-odw.astype(np.float32), 7)
    lights = _dense_lights(rc)
    _render(tensors["in"], lights, z, front=True)

    want_rows = [j for (w, j) in _front_rows(raw, z) if w >= 0.01 and j is not None]
    assert len(want_rows) == 3
    # expected kernel bases, in call order: row-major (row asc); inside a row
    # the R colour calls (bin asc, the §2.3 colour scatter), then the same R
    # bases again for the coverage calls (§2.3: coverage is the same call on
    # (omega_j, omega_j, omega_j | 0 bright), always the L1 kernel).  Each
    # traced kernel is applied four times (colour, coverage, then the two
    # V2c inpaint calls on u = 1 - m: same L1 kernel), 4 x 3R = 144.
    kinds = ("colour", "coverage", "inpaint_colour", "inpaint_coverage")
    expected = []
    for j in sorted(want_rows):
        bases = [(j, ri, fx.scaled_kernel(raw["kernels_front"][ri, j],
                                          Kf, PS, HF)) for ri in range(R)]
        for kind in kinds:
            expected += [(kind,) + b for b in bases]
    for kind in kinds:
        assert {(j, ri) for (k, j, ri, _w) in expected if k == kind} == {
            (j, ri) for j in want_rows for ri in range(R)}
    non_delta = [(c, n) for (c, n) in calls if not (c.max() > 0.5 * c.sum())]
    assert len(non_delta) == len(expected) == 4 * 3 * R, (
        len(non_delta), len(expected))
    for (got, _n), (kind, j, ri, want) in zip(non_delta, expected):
        assert got.shape == want.shape == (Kf, Kf)
        assert np.array_equal(got, want), (
            f"{kind} call of front node {j} bin {ri} not as-is")
    # rotations: every front kernel call (colour and coverage alike) rotates
    # at exactly the wedge angles -(theta_a + 90 deg) of the wedges that bin
    # covers in this frame (the outer bins only exist in the 4 corner wedges
    # of a 4:3 frame); the colour calls and the coverage calls EACH rotate to
    # every one of the 8 wedges.
    basis = _basis(rc)
    starts = [n for (_c, n) in non_delta] + [len(rots)]
    used = {k: set() for k in kinds}
    for i, (kind, j, ri, _w) in enumerate(expected):
        live = [a for a in range(N_ANG)
                if float((basis[ri] * (WEDGE == a)).max()) >= 0.01]
        want_angles = [fx.rot_deg_for_wedge(a) for a in live]
        seg = rots[starts[i]:starts[i + 1]]
        assert seg == want_angles, (kind, j, ri, seg, want_angles)
        used[kind] |= set(live)
    for kind in kinds:
        assert used[kind] == set(range(N_ANG)), kind
    assert len([ri for ri in range(R)
                if all(float((basis[ri] * (WEDGE == a)).max()) >= 0.01
                       for a in range(N_ANG))]) >= 8


def test_spy_catches_a_front_kernel_cropped_to_the_back_box(tensors, monkeypatch):
    """Discriminator for the as-is check: a planted crop of the front block to
    the back box (zero outside the centre 61 px) is seen by the comparison."""
    raw = _raw(tensors["in"])
    k = raw["kernels_front"][3, 7]
    crop = np.zeros_like(k)
    s = (HF - HB) // 2
    crop[s:s + HB, s:s + HB] = k[s:s + HB, s:s + HB]
    Kf = max(3, int(round(HF * PS)) | 1)
    a = fx.scaled_kernel(k, Kf, PS, HF)
    b = fx.scaled_kernel(crop / crop.sum(), Kf, PS, HF)
    assert not np.array_equal(a, b)
    mirrored = fx.scaled_kernel(k[::-1, :].copy(), Kf, PS, HF)
    assert not np.array_equal(a, mirrored)


# ---------------------------------------------------------------------------
# 2. whole-frame equality with the independent expectation
# ---------------------------------------------------------------------------

def _front_depths(raw):
    """Midpoints that together touch every traced front node (and the focus
    row): between grid[d] and grid[d+1] the rows d-1, d, d+1 are active."""
    odw = np.concatenate(([FOCUS], raw["front_object_distances_m"])).astype(np.float32)
    c = -odw
    return [float(-_mid(c, d)) for d in (1, 4, 7, 10, 11)]


def _back_depths(raw):
    od = raw["object_distances_m"].astype(np.float32)
    return [float(_mid(od, d)) for d in (1, 4, 7, 9)]


def _frame_case(tensors, which, z, *, front, occlusion="off"):
    raw = _raw(tensors[which])
    rc = _rc(raw)
    lights = _dense_lights(rc)
    img1 = _image(lights)[..., 0].astype(np.float64)
    lin = _render(tensors[which], lights, z, front=front, occlusion=occlusion)
    if front:
        rows = _front_rows(raw, z)
        kf = raw["kernels_front"]
        g = _expect_gather(img1, rows, lambda j, ri: kf[ri, j], box=HF, rc=rc)
    else:
        rows = _back_rows(raw, z)
        kb = raw["kernels"]
        g = _expect_gather(img1, rows, lambda d, ri: kb[ri, d], box=HB, rc=rc)
    return raw, rc, lights, img1, lin, rows, g


def test_dense_lights_cover_every_bin_every_wedge_and_corners(tensors):
    raw = _raw(tensors["in"])
    rc = _rc(raw)
    lights = _dense_lights(rc)
    basis = _basis(rc)
    bins = {ri for (y, x) in lights for ri in range(R) if basis[ri, y, x] > 0.25}
    wedges = {int(WEDGE[y, x]) for (y, x) in lights}
    corners = [(y, x) for (y, x) in lights if RADIAL[y, x] > 0.9]
    assert bins == set(range(R))
    assert wedges == set(range(N_ANG))
    assert len(corners) >= 8
    # wedge-boundary lights: a 3x3 neighbourhood spans two wedges
    straddle = [(y, x) for (y, x) in lights
                if len({int(v) for v in WEDGE[y - 1:y + 2, x - 1:x + 2].ravel()}) > 1]
    assert len(straddle) >= N_ANG


def test_front_depths_touch_every_traced_front_node(tensors):
    raw = _raw(tensors["in"])
    seen = set()
    for z in _front_depths(raw):
        assert z < FOCUS
        seen |= {j for (w, j) in _front_rows(raw, z) if w >= 0.01 and j is not None}
    assert seen == set(range(F))


def test_back_depths_touch_every_traced_back_node(tensors):
    raw = _raw(tensors["in"])
    seen = set()
    for z in _back_depths(raw):
        assert z > FOCUS
        seen |= {j for (w, j) in _back_rows(raw, z) if w >= 0.01 and j is not None}
    assert seen == set(range(1, D))


@pytest.mark.parametrize("k", range(5))
@pytest.mark.slow
def test_front_frame_equals_independent_expectation(tensors, k):
    raw = _raw(tensors["in"])
    z = _front_depths(raw)[k]
    _raw_, rc, _l, img1, lin, rows, g = _frame_case(tensors, "in", z, front=True)
    _check(lin, img1, g)


@pytest.mark.parametrize("k", range(4))
def test_back_frame_with_switch_on_equals_independent_expectation(tensors, k):
    raw = _raw(tensors["in"])
    z = _back_depths(raw)[k]
    _raw_, rc, _l, img1, lin, rows, g = _frame_case(tensors, "in", z, front=False)
    _check(lin, img1, g)


def test_front_frame_with_occlusion_on_uses_front_kernels(tensors):
    raw = _raw(tensors["in"])
    z = _front_depths(raw)[2]
    _raw_, rc, _l, img1, lin, rows, g = _frame_case(
        tensors, "in", z, front=True, occlusion="on")
    _check(lin, img1, g)


@pytest.mark.slow
def test_front_expectation_check_catches_planted_field_defects(tensors):
    """The whole-frame comparison misses on every planted field defect."""
    raw = _raw(tensors["in"])
    z = _front_depths(raw)[2]
    _raw_, rc, _l, img1, lin, rows, g = _frame_case(tensors, "in", z, front=True)
    _check(lin, img1, g)
    kf = raw["kernels_front"]
    kb = raw["kernels"]
    prov = lambda j, ri: kf[ri, j]  # noqa: E731
    # radial bins reversed
    _miss(lin, img1, _expect_gather(img1, rows, prov, box=HF, rc=rc,
                                    ri_map=lambda ri: R - 1 - ri))
    # wedge index shifted by one
    _miss(lin, img1, _expect_gather(img1, rows, prov, box=HF, rc=rc,
                                    wedge=(WEDGE + 1) % N_ANG))
    # rot_deg sign flipped
    _miss(lin, img1, _expect_gather(img1, rows, prov, box=HF, rc=rc,
                                    rotate=_rot_mut))
    # front kernel mirrored (the pupil-inversion shortcut)
    _miss(lin, img1, _expect_gather(
        img1, rows, lambda j, ri: kf[ri, j][::-1, :].copy(), box=HF, rc=rc))

    # back kernel reused for every front node (nearest |dD| back node)
    def back_as_front(j, ri):
        s = (HF - HB) // 2
        big = np.zeros((HF, HF), dtype=np.float32)
        big[s:s + HB, s:s + HB] = kb[ri, min(j + 1, D - 1)]
        return big
    _miss(lin, img1, _expect_gather(img1, rows, back_as_front, box=HF, rc=rc))
    # one single global kernel (bin 6 everywhere, no wedge rotation)
    _miss(lin, img1, _expect_gather(img1, rows, prov, box=HF, rc=rc,
                                    ri_map=lambda ri: 6,
                                    rotate=lambda k2d, a: fx.rotate_renorm(k2d, 0)))


# ---------------------------------------------------------------------------
# 3. tail direction: front inward vs back outward, corners and boundaries
# ---------------------------------------------------------------------------

def _sparse_lights():
    """(y, x, unit radial (ux, uy)) - 8 wedge centres at rf 0.5, 4 corner
    lights at rf 0.92 and 4 lights on wedge boundaries at rf 0.55."""
    out = []
    for a in range(N_ANG):
        th = _wedge_centre(a)
        out.append((_light_at(0.5, th), th, "wedge"))
    diag = np.arctan2(CY, CX)
    for th in (diag, np.pi - diag, -diag, -np.pi + diag):
        out.append((_light_at(0.92, th), th, "corner"))
    for th in (0.0, np.pi / 4, -np.pi / 2, 3 * np.pi / 4):
        out.append((_light_at(0.55, th), th, "boundary"))
    res = []
    for p, th, kind in out:
        assert p is not None
        y, x = p
        u = np.array([x - CX, y - CY], dtype=np.float64)
        res.append((y, x, u / np.linalg.norm(u), kind))
    return res


def _radial_moments(lin, lights, win=14):
    """Per light: (kind, cos(displacement, radial), |displacement| px,
    radial_frac, window energy)."""
    lum = lin.mean(axis=2)
    res = []
    for (y, x, u, kind) in lights:
        y0, y1 = max(0, y - win), min(H, y + win + 1)
        x0, x1 = max(0, x - win), min(W, x + win + 1)
        sub = lum[y0:y1, x0:x1]
        e = float(sub.sum())
        assert e > 0
        ys, xs = np.indices(sub.shape)
        dy = (sub * ys).sum() / e + y0 - y
        dx = (sub * xs).sum() / e + x0 - x
        v = np.array([dx, dy])
        n = float(np.linalg.norm(v))
        c = float(v @ u / n) if n > 0 else 0.0
        res.append((kind, c, n, float(RADIAL[y, x]), e))
    return res


def _tail_render(tensors, which, *, front, kinds=("wedge", "corner")):
    raw = _raw(tensors[which])
    lights = [L for L in _sparse_lights() if L[3] in kinds]
    if front:
        odw = np.concatenate(([FOCUS], raw["front_object_distances_m"])).astype(np.float32)
        z = float(-_mid(-odw, 7))        # deep front: alpha = 0
    else:
        z = float(_mid(raw["object_distances_m"].astype(np.float32), 6))
    lin = _render(tensors[which], [(y, x) for (y, x, _u, _k) in lights], z, front=front)
    return _radial_moments(lin, lights)


def _bad(mom, *, inward):
    return [(k, round(c, 3), round(n, 2), round(rf, 3)) for (k, c, n, rf, _e) in mom
            if n <= 1.0 or (c > -0.9 if inward else c < 0.9)]


def test_front_tail_stored_inward_renders_inward_at_every_wedge_and_corner(tensors):
    mom = _tail_render(tensors, "in", front=True)
    assert sum(1 for m in mom if m[3] > 0.9) == 4      # corner lights present
    assert sum(1 for m in mom if m[0] == "wedge") == N_ANG
    bad = _bad(mom, inward=True)
    assert not bad, f"front lights not pointing inward: {bad}"


def test_back_tail_stored_outward_renders_outward_with_switch_on(tensors):
    mom = _tail_render(tensors, "in", front=False)
    bad = _bad(mom, inward=False)
    assert not bad, f"back lights not pointing outward: {bad}"


def test_front_tail_stored_outward_is_not_flipped_by_the_renderer(tensors):
    """No renderer-side mirror/flip of front kernels: the trace decides."""
    mom = _tail_render(tensors, "out", front=True)
    bad = _bad(mom, inward=False)
    assert not bad, f"outward-stored front lights rendered not outward: {bad}"


@pytest.mark.slow
def test_wedge_seam_outward_tails_keep_direction(tensors):
    """On a wedge seam an OUTWARD tail (back, or a front stored outward)
    still points outward (the seam only changes its energy; see the xfail)."""
    for which, front in (("in", False), ("out", True)):
        mom = _tail_render(tensors, which, front=front, kinds=("boundary",))
        assert len(mom) == 4
        bad = _bad(mom, inward=False)
        assert not bad, (which, front, bad)


@pytest.mark.xfail(strict=True, reason=(
    "FINDING (shared hard-wedge output gather in _apply_kernel, back pass "
    "too; not a Tier A coding error, not fixable inside Tier A without moving "
    "pins or breaking the reproduce-quirks rule; OPEN ITEM for the user): "
    "the gather evaluates rot_{wedge(p)}(K) at the OUTPUT pixel and each "
    "wedge's kernel is 22.5 deg off the radial, so a light on one of the 8 "
    "wedge seams renders differently from a light at a wedge centre. Real v2 "
    "tensors at the kitchen scale (pix_scale 0.35854, rf 0.55): the radial "
    "centroid moves inward on seams for back and front alike (lens 50 back "
    "d10 +0.32 -> -0.90 px, back d5 +0.62 -> -0.44, front f12 -2.76 -> "
    "-4.45; lens 35 front f12 +0.11 -> -1.77), energy 0.93-1.11 of a centre "
    "light. Synthetic worst case (thin off-centre lobe): an inward lobe "
    "vanishes on the seam (energy 0.53 vs 0.98), an outward lobe is "
    "rendered twice (1.38 front, 1.57 back)."))
@pytest.mark.slow
def test_wedge_seam_inward_front_tail_survives_and_conserves_energy(tensors):
    centre = _tail_render(tensors, "in", front=True, kinds=("wedge",))
    seam = _tail_render(tensors, "in", front=True, kinds=("boundary",))
    e_centre = float(np.median([m[4] for m in centre]))
    bad = _bad(seam, inward=True)
    assert not bad, f"inward front tail lost on the wedge seams: {bad}"
    for m in seam:
        assert abs(m[4] / e_centre - 1.0) <= 0.10, (
            f"seam light energy {m[4]:.3f} vs wedge-centre {e_centre:.3f}")


# ---------------------------------------------------------------------------
# 4. zoom placement: a centred, radially symmetric front PSF renders centred
# ---------------------------------------------------------------------------

def _symmetric_v2(tmp_path, sigma=8.0):
    """v2 file whose front kernels are centred isotropic Gaussians."""
    base = make_synthetic_v1_dict(R=R, H=HB)
    base["kernels"] = _back_kernels()
    base["corpus_ref_long_edge"] = np.int64(REF)
    c = HF // 2
    g = _gauss(HF, c, c, sigma)
    kf = np.broadcast_to((g / g.sum()).astype(np.float32), (R, F, HF, HF)).copy()
    d = rk.assemble_front_block(
        base, kf, np.asarray(FH2, dtype=np.float64),
        front_transmission=np.full((R, F), 0.98),
        front_transmission_nominal_disc=np.ones((R, F)),
        front_pixel_pitch_um=np.full((R, F), 0.8),
        front_build=np.array("optiland 0.6.3 seed=24 rays_grid=1600 git=adv35f"),
    )
    p = tmp_path / "v2_sym.npz"
    np.savez(str(p), **d)
    return p


def _symmetric_light_offsets(path, pix_scale):
    t = load_tensor(path)
    t["corpus_ref_long_edge"] = W / pix_scale
    lights = [_light_at(0.5, _wedge_centre(a)) for a in range(N_ANG)]
    img = _image(lights)
    odw = np.concatenate(([FOCUS], t["front"]["object_distances_m"])).astype(np.float32)
    z = float(-_mid(-odw, 7))
    _u8, lin = convolve.render(
        img, t, depth_m=np.full((H, W), np.float32(z), np.float32),
        hdr_source="none", front_focus=True, front_mask=np.ones((H, W), bool))
    lum = np.asarray(lin, np.float64).mean(axis=2)
    offs = []
    for (y, x) in lights:
        y0, x0 = max(0, y - 16), max(0, x - 16)
        sub = lum[y0:y + 17, x0:x + 17]
        e = float(sub.sum())
        assert e > 0.5, (y, x, e)
        ys, xs = np.indices(sub.shape)
        offs.append(float(np.hypot((sub * ys).sum() / e + y0 - y,
                                   (sub * xs).sum() / e + x0 - x)))
    assert len(offs) == N_ANG and all(np.isfinite(offs)), offs
    return offs


def test_symmetric_front_psf_renders_centred_when_zoomed_box_is_odd(tmp_path):
    """Control: 183 * 0.4973 rounds to 91 (odd) -> no placement offset."""
    offs = _symmetric_light_offsets(_symmetric_v2(tmp_path), 0.4973)
    assert max(offs) <= 0.05, offs


@pytest.mark.xfail(strict=True, reason=(
    "FINDING (pre-existing in convolve._build_basis_kernel, shared by the "
    "back pass; a fix moves pins, so it goes to the user; the same -0.5 px "
    "paste was fixed for the d0 delta only in Q-b, CHANGELOG 'Q-b "
    "R-infocus-delta', and the code comment defers d>=1 centring to "
    "B4 / R-highlight-guard): when round(box * pix_scale) is EVEN the zoomed "
    "kernel is pasted at the top-left of the odd scaled_ksize box, shifting "
    "it by (-0.5, -0.5) px = +0.5 px OUTWARD and 0.5 px tangential after "
    "rot_deg. New in s35: at the kitchen scale (pix_scale 0.35854) the back "
    "box 183 (-> 66) and the lens-35 front box 251 (-> 90) are biased, the "
    "lens-50 front box 243 (-> 87) is not; no bias at native. Real v2 probe: "
    "lens-35 front f5 at r9/r10 is traced -0.13/-0.33 px (inward, at 2048) "
    "and renders +0.40/+0.16 px (outward); lens-35 corner lights (rf 0.93) "
    "at f4 render +0.24/+0.48 px outward although the r10/r11 f4 kernels are "
    "traced inward (-0.12/-0.34 px)."))
def test_symmetric_front_psf_renders_centred_when_zoomed_box_is_even(tmp_path):
    """183 * 0.5 rounds to 92 (even): the light must still render centred."""
    offs = _symmetric_light_offsets(_symmetric_v2(tmp_path), 0.5)
    assert max(offs) <= 0.05, offs


# ---------------------------------------------------------------------------
# 5. as-is outer box: front mass outside the back-box crop reaches the frame
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_front_outer_box_mass_is_rendered_not_cropped(tmp_path):
    """Front kernels with REAL mass outside the centre crop of the back box
    (the shipped-shape fixture: back 183, front 203, two far lobes plus a
    sigma-38 diffuse tail) render exactly as the independent expectation
    with the FULL front box, and a crop-to-back-box-and-renormalise mutant
    misses (the reason lens 35 needs a 251 box: tails are lens character)."""
    from tests.fixtures.synthetic_tensor_v2 import H_BACK, H_FRONT, make_synthetic_v2_dict

    d = make_synthetic_v2_dict()
    d["corpus_ref_long_edge"] = np.int64(REF)
    p = tmp_path / "v2_outer.npz"
    np.savez(str(p), **d)
    raw = _raw(p)
    kf = raw["kernels_front"]
    s = (H_FRONT - H_BACK) // 2
    inside = np.zeros((H_FRONT, H_FRONT), bool)
    inside[s:s + H_BACK, s:s + H_BACK] = True
    outside_mass = float(kf[..., ~inside].sum(axis=-1).min())
    assert outside_mass > 1e-3, outside_mass
    rc = _rc(raw)
    lights = _dense_lights(rc)
    img1 = _image(lights)[..., 0].astype(np.float64)
    odw = np.concatenate(([FOCUS], raw["front_object_distances_m"])).astype(np.float32)
    z = float(-_mid(-odw, 7))
    lin = _render(p, lights, z, front=True)
    rows = _front_rows(raw, z)
    g = _expect_gather(img1, rows, lambda j, ri: kf[ri, j], box=H_FRONT, rc=rc)
    _check(lin, img1, g)

    def cropped(j, ri):
        k = np.where(inside, kf[ri, j], np.float32(0.0)).astype(np.float32)
        return (k / k.sum()).astype(np.float32)
    _miss(lin, img1, _expect_gather(img1, rows, cropped, box=H_FRONT, rc=rc))
