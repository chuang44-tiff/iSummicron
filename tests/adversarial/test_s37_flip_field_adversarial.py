"""s37 Tier D adversarial (FIELD lens): field dependence survives the flip.

locked-spec-s37-flip.md §5 lens "field": synthetic tensors only, with the v3
grid shape (11 back nodes on the R1 diopter list, 12 front nodes on the FH2
list, 12 radial bins), WRITTEN to ``tmp_path`` and loaded through
``RenderOptions.tensor_path`` (so ``load_tensor`` / ``validate_v2`` and the
whole ``render_image`` pipeline run: tap anchor, diopter mapping, signed front
lookup, tents or legacy weights, identity snap, odd or legacy box). Real v3
coverage arrives after REPIN through the shipped files (flip lens).

Every render runs twice, and every assertion must hold for both:

* ``default``  - no switch passed: on the branch the RenderOptions defaults are
  legacy, after REPIN they are tent + odd (R15.1). The test reads the
  EFFECTIVE ``opts.back_blend`` / ``opts.box_parity`` to build its expectation
  and never asserts the default's value (the flip lens owns that).
* ``tent_odd`` - the explicit flipped values, identical before and after REPIN.

What is attacked (each with a planted mutant that must trip the check):

1. **Reachability.** Spies on ``convolve._build_basis_kernel`` and
   ``convolve.ndimage_rotate`` (the reference back gather and the front
   executor both reach them through the ``convolve`` module attribute) record
   every (block, node, radial bin, wedge) the default render rotates. Every
   traced back node 1..10, every front row 1..12, all 12 radial bins and all
   8 wedges must be reached. A scrambled per-pixel depth scene puts every
   node in every (bin, wedge) cell.
2. **Own slice.** Every kernel the render builds for (block, node, bin) equals
   the independent expectation from ITS OWN source slice (legacy zoom via
   ``front_expect.scaled_kernel`` at an odd zoomed side or under the legacy
   box; the Q-C1 ``trans`` affine resample written here for an even side
   under ``odd``) and is NOT the neighbour's, a flipud / fliplr / rot180
   mirror, or the neighbour midpoint (render-level only: R13.1 keeps the
   data-level interpolation threshold out of this round).
3. **Corner tails.** Unit lights at radial_frac 0.88 on the four diagonals of
   a non-square frame, whole frame on a far back node, the cap and a far front
   node: the rendered spot keeps the traced outer-ring energy (tail fraction
   within [0.75, 1.33] of the source kernel's), and a source tensor whose
   outer ring is zeroed (the crop mutant) fails the same check.

Two scales on a 144 px frame: pix_scale 0.25 (back 183 -> 46, front 199 -> 50:
both EVEN, the shipped 2048 case) and 144/585 (45 / 49: both ODD). Nothing under ``runs/``,
no other checkout, no gpu legs, no skips. Renders compare kernels and
pixel statistics of ONE engine (reference); no cross-FFT bit-identity.
"""
from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage

from summicron.psf_model import ray_kernel as rk
from summicron.render import convolve
from tests.fixtures import front_expect as fx
from tests.fixtures.synthetic_tensor_v2 import fixture_pitch_um, fixture_scale_keys

FOCUS = 0.7
R, D = 12, 11
N_ANG = 8
OUT = rk.OUTWARD_ROW_SIGN
BOX_B, BOX_F = 183, 199                       # front > back: E10 mass rule applies
# R1: 10 back nodes in diopters behind the 0.7 m focus; the last is the 20 m cap.
BACK_DD = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2,
                    1.0 / FOCUS - 1.0 / 20.0])
V3_OD = np.concatenate(([FOCUS], 1.0 / (1.0 / FOCUS - BACK_DD)))
FRONT_DD = np.array([0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0])
F = len(FRONT_DD)

# frame side N, corpus_ref -> pix_scale N / corpus_ref
SCALES = {
    "even": (144, 576),    # ps 0.25: back Z 46, front Z 50 (both even)
    "odd": (144, 585),     # ps 0.24615: back Z 45, front Z 49 (both odd)
}
SWITCHES = {
    "default": {},
    "tent_odd": {"back_blend": "tent", "box_parity": "odd"},
}


@pytest.fixture(autouse=True)
def _live_modules():
    """Spies must patch the LIVE modules (other tests may reload them)."""
    import importlib
    g = globals()
    g["convolve"] = importlib.import_module("summicron.render.convolve")
    yield


# ---------------------------------------------------------------------------
# synthetic v3-grid tensor: outward comets with a halo ring, distinct per
# (block, bin, node), never a delta after zoom, front mass outside the back crop
# ---------------------------------------------------------------------------

def _g(n, cy, cx, sy, sx):
    ys = np.arange(n, dtype=np.float64)[:, None] - cy
    xs = np.arange(n, dtype=np.float64)[None, :] - cx
    return np.exp(-(ys * ys / (2 * sy * sy) + xs * xs / (2 * sx * sx)))


def _ring(n, rad, width):
    c = n // 2
    ys = np.arange(n, dtype=np.float64)[:, None] - c
    xs = np.arange(n, dtype=np.float64)[None, :] - c
    rr = np.hypot(ys, xs)
    return np.exp(-((rr - rad) ** 2) / (2 * width * width))


RING_FRAC = 0.10        # energy share of the halo ring (the "tail")


def _comet(n, r, k, front):
    """Core + an OUTWARD lobe (row c + OUT * L, off-axis column so every D4
    mirror differs) + a halo ring at 0.82 of the half box carrying RING_FRAC of
    the energy (the field-edge tail a crop would remove)."""
    c = n // 2
    L = 22 + 3 * k + r + (6 if front else 0)
    s0 = 6.0 + 0.6 * k + 0.25 * r
    core = _g(n, c, c + 0.5 * (k % 3), s0, 1.15 * s0)
    lobe = _g(n, c + OUT * L, c + 3 + (k % 3) + 0.3 * r,
              5.0 + 0.5 * k, 8.0 + 0.4 * r)
    body = core / core.sum() + (0.6 + 0.05 * k) * lobe / lobe.sum()
    if front:
        body = body + 0.02 * _g(n, c, c, 40.0, 40.0) / _g(n, c, c, 40.0, 40.0).sum()
    body = body / body.sum() * (1.0 - RING_FRAC)
    ring = _ring(n, 0.82 * c, 2.5 + 0.1 * k)
    out = body + RING_FRAC * ring / ring.sum()
    return out / out.sum()


def _back_kernels(crop=False):
    k = np.zeros((R, D, BOX_B, BOX_B))
    for r in range(R):
        for d in range(1, D):
            k[r, d] = _comet(BOX_B, r, d, front=False)
    if crop:
        k = _crop_ring(k, BOX_B)
    return k.astype(np.float32)


def _front_kernels(crop=False):
    k = np.zeros((R, F, BOX_F, BOX_F))
    for r in range(R):
        for j in range(F):
            k[r, j] = _comet(BOX_F, r, j + 1, front=True)
    if crop:
        k = _crop_ring(k, BOX_F)
    return k.astype(np.float32)


def _crop_ring(k, n):
    """The crop mutant: zero everything beyond 0.6 of the half box (the halo
    ring), then L1-renormalise (what 'clip the tail to pass a gate' does)."""
    c = n // 2
    ys = np.arange(n)[:, None] - c
    xs = np.arange(n)[None, :] - c
    keep = np.hypot(ys, xs) <= 0.6 * c
    out = k * keep
    s = out.sum(axis=(-1, -2), keepdims=True)
    return np.where(s > 0, out / np.where(s > 0, s, 1.0), out)


def _tensor_dict(corpus_ref, crop=False):
    base = rk.assemble_tensor(
        _back_kernels(crop=crop),
        {"object_distances_m": V3_OD.copy(),
         "defocus_ratios": np.linspace(0.0, 1.0, D)})
    d = rk.assemble_front_block(
        base, _front_kernels(crop=crop), FRONT_DD.copy(),
        front_transmission=np.full((R, F), 0.98),
        front_transmission_nominal_disc=np.full((R, F), 1.0),
        front_pixel_pitch_um=np.full((R, F), fixture_pitch_um(corpus_ref)),
        front_build=np.array("optiland 0.6.3 seed=24 rays_grid=1600 git=s37-flip-field"))
    d["back_diopters"] = BACK_DD.copy()
    d["corpus_ref_long_edge"] = np.int64(corpus_ref)
    d.update(fixture_scale_keys(R, D, corpus_ref))
    return d


_NPZ_CACHE: dict = {}


def _npz(tmp_path_factory, corpus_ref, crop=False):
    key = (corpus_ref, crop)
    if key not in _NPZ_CACHE:
        p = tmp_path_factory.mktemp("s37flipfield") / f"v3_{corpus_ref}_{int(crop)}.npz"
        np.savez(str(p), **_tensor_dict(corpus_ref, crop=crop))
        _NPZ_CACHE[key] = p
    return _NPZ_CACHE[key]


# ---------------------------------------------------------------------------
# the expectation, written here
# ---------------------------------------------------------------------------

def _K(box, ps):
    return max(3, int(round(box * ps)) | 1)


def _trans(k2d, ps):
    """Q-C1 ``trans`` (R7): even zoomed side Z -> K = Z + 1 in ONE affine
    resample whose centre stays on the pixel centre (locked-spec-s37-blend)."""
    n = k2d.shape[0]
    Z = int(round(n * ps))
    Ks = Z + 1
    s = (Z - 1) / (n - 1)
    ci, co = (n - 1) / 2.0, (Ks - 1) / 2.0
    out = ndimage.affine_transform(
        np.asarray(k2d, dtype=np.float32), [1.0 / s, 1.0 / s],
        offset=ci - co / s, output_shape=(Ks, Ks), order=3,
        mode="constant", cval=0.0).astype(np.float32)
    out = np.maximum(out, 0.0)
    return out / out.sum()


def _expected(k2d, ps, parity):
    n = k2d.shape[0]
    if parity == "odd" and int(round(n * ps)) % 2 == 0:
        return _trans(k2d, ps)
    return fx.scaled_kernel(k2d, _K(n, ps), ps, n)


# ---------------------------------------------------------------------------
# scenes
# ---------------------------------------------------------------------------

def _z(s):
    """Depth of a signed diopter offset ``s`` (front positive, back negative)."""
    return 1.0 / (1.0 / FOCUS + s)


NODE_DEPTHS = [_z(-dd) for dd in BACK_DD] + [_z(dd) for dd in FRONT_DD]


def _cells(n):
    """(H, W) masks of every (radial bin, wedge) cell the renderer forms: the
    pixel has basis weight > 0 for bin ri and lies in wedge a."""
    cy = cx = (n - 1) / 2.0
    ys = np.arange(n, dtype=np.float32) - np.float32(cy)
    xs = np.arange(n, dtype=np.float32) - np.float32(cx)
    rf = (np.hypot(ys[:, None], xs[None, :]) /
          np.float32(np.hypot(cy, cx))).astype(np.float32)
    wedge = ((np.arctan2(ys[:, None], xs[None, :]) + np.pi) / (2 * np.pi)
             * N_ANG).astype(np.int32) % N_ANG
    rc = 0.5 * (rk.RADIAL_EDGES[:-1] + rk.RADIAL_EDGES[1:])
    basis = convolve._radial_basis_weights(rf, rc)
    return [(ri, a, (basis[ri] > 0) & (wedge == a))
            for ri in range(R) for a in range(N_ANG)]


def scramble_scene(n):
    """Every back and front node present in every (bin, wedge) cell, the tap
    3x3 (plus margin) at 0.7 m, a few pixels past the cap and past +2.0 D."""
    rng = np.random.default_rng(3701)
    depth = np.full((n, n), np.nan, dtype=np.float64)
    tap = n // 2
    depth[tap - 3:tap + 4, tap - 3:tap + 4] = FOCUS
    # a few pixels beyond the back cap and beyond the last front node, reserved
    # before the assignment (inner rows, so no small corner cell loses a pixel)
    depth[tap + 8, tap - 2:tap + 1] = 40.0
    depth[tap - 8, tap:tap + 2] = _z(2.4)
    nodes = list(range(len(NODE_DEPTHS)))
    cells = sorted(_cells(n), key=lambda c: int(c[2].sum()))
    assigned = np.full((n, n), -1, dtype=np.int32)
    assigned[~np.isnan(depth)] = -2
    for _ri, _a, m in cells:
        have = set(np.unique(assigned[m & (assigned >= 0)]).tolist())
        free = np.flatnonzero((m & (assigned == -1)).ravel())
        rng.shuffle(free)
        missing = [k for k in nodes if k not in have]
        if len(free) < len(missing):
            raise AssertionError(
                f"cell (ri={_ri}, a={_a}) has {len(free)} free px for "
                f"{len(missing)} missing nodes: frame too small")
        for k, p in zip(missing, free):
            assigned.flat[p] = k
    rest = np.flatnonzero((assigned == -1).ravel())
    assigned.flat[rest] = rng.integers(0, len(nodes), size=rest.size)
    for k, z in enumerate(NODE_DEPTHS):
        depth[assigned == k] = z
    img = rng.uniform(0.15, 0.6, size=(n, n, 3)).astype(np.float32)
    return img, depth.astype(np.float32)


def _write_png(path, img):
    from PIL import Image
    u8 = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
    Image.fromarray(u8, "RGB").save(path)


def _opts(img_path, npz, sw, **kw):
    from summicron.render.api import RenderOptions
    return RenderOptions(
        image_path=img_path, tensor_path=npz, focus_xy=(0.5, 0.5),
        hdr_source="none", save=False, return_linear=True, **sw, **kw)


# ---------------------------------------------------------------------------
# capture: spies on the reference kernel pipeline, reached from render_image
# ---------------------------------------------------------------------------

def _rot_to_wedge(rot_deg):
    return int(round((-rot_deg - 90.0) / 45.0 + N_ANG / 2 - 0.5)) % N_ANG


def _capture(monkeypatch, tmp_path, img, depth, npz, sw, *, plant=None, **kw):
    """Run render_image(RenderOptions) with only extract_lidar_depth patched;
    return (result, opts, kernels{(block, node, ri): k}, rotations set)."""
    from summicron.depth import estimate as est
    from summicron.render.api import render_image

    n_h, n_w = depth.shape
    png = tmp_path / "in.png"
    _write_png(png, img)
    monkeypatch.setattr(
        est, "extract_lidar_depth",
        lambda p, target_hw=None, **k: depth.copy())
    # s42: the spies below see the path without edge layers (the default's path
    # when no depth step is found); the layers build their kernels elsewhere.
    from summicron.render import _layers
    monkeypatch.setattr(_layers, "find_cuts", lambda D, *a, **k: [])
    kernels = {}
    rots = set()
    cur = {}
    real_b = convolve._build_basis_kernel
    real_r = convolve.ndimage_rotate

    def b(ri, node, use_idx, ratios, kern, *a, **k):
        block = "back" if kern.shape[-1] == BOX_B else "front"
        node = int(node)                     # front: kf_all row, 0 = delta, j = file j-1
        out = real_b(ri, node, use_idx, ratios, kern, *a, **k)
        if plant is not None:
            out = plant(block, int(ri), node, kern, out, a, k)
        cur.update(block=block, node=node, ri=int(ri))
        kernels.setdefault((block, node, int(ri)), np.array(out, copy=True))
        return out

    def rot(x, rot_deg, *a, **k):
        if cur:
            a_idx = _rot_to_wedge(rot_deg)
            if plant is not None and getattr(plant, "drop_wedge", None) == a_idx:
                x = np.zeros_like(x)
                x[x.shape[0] // 2, x.shape[1] // 2] = 1.0
                rots.add((cur["block"], cur["node"], cur["ri"], -1))
            else:
                rots.add((cur["block"], cur["node"], cur["ri"], a_idx))
        return real_r(x, rot_deg, *a, **k)

    monkeypatch.setattr(convolve, "_build_basis_kernel", b)
    monkeypatch.setattr(convolve, "ndimage_rotate", rot)
    opts = _opts(png, npz, sw, **kw)
    res = render_image(opts)
    monkeypatch.setattr(convolve, "_build_basis_kernel", real_b)
    monkeypatch.setattr(convolve, "ndimage_rotate", real_r)
    return res, opts, kernels, rots


# ---------------------------------------------------------------------------
# checks (pure functions, so the planted mutants run through the same code)
# ---------------------------------------------------------------------------

def _required():
    req = set()
    for ri in range(R):
        for a in range(N_ANG):
            for d in range(1, D):
                req.add(("back", d, ri, a))
            for j in range(1, F + 1):
                req.add(("front", j, ri, a))
    return req


def _reach_problems(rots):
    missing = sorted(_required() - rots)
    probs = []
    if missing:
        probs.append(f"{len(missing)} (block, node, bin, wedge) never rotated, "
                     f"e.g. {missing[:6]}")
    bad = sorted(x for x in rots if x[3] == -1)
    if bad:
        probs.append(f"{len(bad)} rotations of a non-traced kernel, e.g. {bad[:4]}")
    return probs


def _source(t, block, node, ri):
    if block == "back":
        return np.asarray(t["kernels"][ri, node], dtype=np.float32)
    return np.asarray(t["kernels_front"][ri, node - 1], dtype=np.float32)


def _close(a, b, tol=2e-6):
    return a.shape == b.shape and float(np.max(np.abs(a - b))) <= tol


def _slice_problems(kernels, t, ps, parity):
    probs = []
    seen = {("back", d) for d in range(1, D)} | {("front", j) for j in range(1, F + 1)}
    for (block, node, ri), got in sorted(kernels.items()):
        if block == "back" and node == 0:
            continue
        if block == "front" and node == 0:
            continue
        src = _source(t, block, node, ri)
        want = _expected(src, ps, parity)
        if not _close(got, want):
            diff = (float(np.max(np.abs(got - want)))
                    if got.shape == want.shape else f"shape {got.shape} vs {want.shape}")
            probs.append(f"{block} node {node} bin {ri}: not its own slice ({diff})")
            continue
        lo, hi = (1, D - 1) if block == "back" else (1, F)
        alts = {"flipud": np.flipud(src), "fliplr": np.fliplr(src),
                "rot180": np.rot90(src, 2)}
        for nb in (node - 1, node + 1):
            if lo <= nb <= hi:
                alts[f"node {nb}"] = _source(t, block, nb, ri)
        if lo <= node - 1 and node + 1 <= hi:
            mid = 0.5 * (_source(t, block, node - 1, ri).astype(np.float64)
                         + _source(t, block, node + 1, ri).astype(np.float64))
            alts["midpoint"] = (mid / mid.sum()).astype(np.float32)
        for name, alt in alts.items():
            e = _expected(np.ascontiguousarray(alt), ps, parity)
            if float(np.max(np.abs(got - e))) < 1e-4 * float(got.max()):
                probs.append(f"{block} node {node} bin {ri}: equals the {name} kernel")
        seen.discard((block, node))
    if seen:
        probs.append(f"nodes never built: {sorted(seen)}")
    return probs


# ---------------------------------------------------------------------------
# fast: the fixture itself (cheap guards so the slow checks are not blind)
# ---------------------------------------------------------------------------

def test_synthetic_v3_file_loads_with_r1_grid_and_both_blocks(tmp_path_factory):
    t = convolve.load_tensor(_npz(tmp_path_factory, SCALES["even"][1]))
    np.testing.assert_allclose(t["object_distances_m"], V3_OD, rtol=1e-12, atol=0)
    np.testing.assert_allclose(t["signed"]["back_diopters"], BACK_DD, atol=0)
    assert t["kernels"].shape == (R, D, BOX_B, BOX_B)
    assert t["front"]["kernels"].shape == (R, F, BOX_F, BOX_F)
    np.testing.assert_allclose(t["front"]["signed_diopters"], FRONT_DD, atol=0)
    assert len(t["signed"]["signed_diopters"]) == D + F
    assert int(t["signed"]["focus_index"]) == D - 1


@pytest.mark.parametrize("scale", list(SCALES))
def test_zoomed_sides_have_the_intended_parity(scale):
    n, cref = SCALES[scale]
    ps = n / cref
    zb, zf = int(round(BOX_B * ps)), int(round(BOX_F * ps))
    want = 0 if scale == "even" else 1
    assert zb % 2 == want and zf % 2 == want, (zb, zf)


@pytest.mark.parametrize("scale", list(SCALES))
@pytest.mark.parametrize("parity", ["legacy", "odd"])
def test_every_traced_node_stays_a_non_delta_after_zoom(scale, parity):
    """So wedge reachability cannot differ across the flip: the legacy content
    test (max > 0.5 sum) never fires on a traced node at either scale."""
    n, cref = SCALES[scale]
    ps = n / cref
    t = _tensor_dict(cref)
    for ri in range(R):
        for d in range(1, D):
            k = _expected(np.asarray(t["kernels"][ri, d]), ps, parity)
            assert k.max() < 0.2 * k.sum(), ("back", d, ri)
        for j in range(F):
            k = _expected(np.asarray(t["kernels_front"][ri, j]), ps, parity)
            assert k.max() < 0.2 * k.sum(), ("front", j, ri)


@pytest.mark.parametrize("scale", list(SCALES))
def test_scramble_scene_puts_every_node_in_every_bin_wedge_cell(scale):
    n, _ = SCALES[scale]
    _img, depth = scramble_scene(n)
    for ri, a, m in _cells(n):
        vals = depth[m]
        for z in NODE_DEPTHS:
            assert np.any(vals == np.float32(z)), (ri, a, z)


def test_corner_ring_energy_survives_zoom_and_the_crop_mutant_removes_it():
    ps = SCALES["even"][0] / SCALES["even"][1]
    t = _tensor_dict(SCALES["even"][1])
    tc = _tensor_dict(SCALES["even"][1], crop=True)
    for parity in ("legacy", "odd"):
        good = _expected(np.asarray(t["kernels"][11, 7]), ps, parity)
        bad = _expected(np.asarray(tc["kernels"][11, 7]), ps, parity)
        assert _tail_frac(good) > 0.07
        assert _tail_frac(bad) < 0.02


def _tail_frac(k, frac=0.62):
    n = k.shape[0]
    c = (n - 1) / 2.0
    ys = np.arange(n)[:, None] - c
    xs = np.arange(n)[None, :] - c
    far = np.hypot(ys, xs) > frac * c
    return float(k[far].sum() / k.sum())


# ---------------------------------------------------------------------------
# slow: reachability + own slice through render_image(RenderOptions)
# ---------------------------------------------------------------------------

_RUNS: dict = {}


def _run(monkeypatch, tmp_path, tmp_path_factory, scale, sw_name, plant=None):
    n, cref = SCALES[scale]
    img, depth = scramble_scene(n)
    npz = _npz(tmp_path_factory, cref)
    res, opts, kernels, rots = _capture(
        monkeypatch, tmp_path, img, depth, npz, SWITCHES[sw_name], plant=plant)
    t = dict(np.load(str(npz)))
    return res, opts, kernels, rots, t, n / cref


@pytest.mark.slow
@pytest.mark.parametrize("sw_name", list(SWITCHES))
@pytest.mark.parametrize("scale", list(SCALES))
def test_default_render_reaches_every_node_bin_wedge_from_its_own_slice(
        monkeypatch, tmp_path, tmp_path_factory, scale, sw_name):
    res, opts, kernels, rots, t, ps = _run(
        monkeypatch, tmp_path, tmp_path_factory, scale, sw_name)
    if sw_name == "tent_odd":
        assert opts.back_blend == "tent" and opts.box_parity == "odd"
    out = np.asarray(res.output_linear)
    assert np.isfinite(out).all() and out.shape[:2] == (SCALES[scale][0],) * 2
    probs = _reach_problems(rots) + _slice_problems(kernels, t, ps, opts.box_parity)
    assert not probs, "\n".join(probs[:20])


# ---- planted mutants: the same checks must trip ------------------------------

def _plant_neighbour(block, ri, node, kern, out, a, k):
    if block == "back" and node == 5:
        return _REAL_BUILD[0](ri, 6, True, None, kern, *a, **k)
    return out


def _plant_mirror(block, ri, node, kern, out, a, k):
    if block == "front" and node == 4 and ri == 11:
        return np.ascontiguousarray(np.flipud(out))
    return out


def _plant_midpoint(block, ri, node, kern, out, a, k):
    if block == "back" and node == 7 and ri == 3:
        lo = _REAL_BUILD[0](ri, 6, True, None, kern, *a, **k).astype(np.float64)
        hi = _REAL_BUILD[0](ri, 8, True, None, kern, *a, **k).astype(np.float64)
        m = 0.5 * (lo + hi)
        return (m / m.sum()).astype(np.float32)
    return out


def _plant_crop(block, ri, node, kern, out, a, k):
    if block == "back" and node == 10 and ri == 11:
        return _crop_ring(out[None, None].astype(np.float64), out.shape[0])[0, 0].astype(
            np.float32)
    return out


def _plant_drop_node(block, ri, node, kern, out, a, k):
    """Front row 12 (+2.0 D) served by row 11: a dropped node."""
    if block == "front" and node == F:
        return _REAL_BUILD[0](ri, F - 1, True, None, kern, *a, **k)
    return out


def _plant_drop_wedge(block, ri, node, kern, out, a, k):
    return out


_plant_drop_wedge.drop_wedge = 6
_REAL_BUILD: list = []

PLANTS = {
    "neighbour_reuse": _plant_neighbour,
    "front_mirror": _plant_mirror,
    "midpoint": _plant_midpoint,
    "crop_ring": _plant_crop,
    "drop_front_node": _plant_drop_node,
    "drop_wedge": _plant_drop_wedge,
}


@pytest.mark.slow
@pytest.mark.parametrize("name", list(PLANTS))
def test_planted_mutant_trips_the_reach_or_slice_check(
        monkeypatch, tmp_path, tmp_path_factory, name):
    _REAL_BUILD[:] = [convolve._build_basis_kernel]
    _res, opts, kernels, rots, t, ps = _run(
        monkeypatch, tmp_path, tmp_path_factory, "even", "tent_odd",
        plant=PLANTS[name])
    probs = _reach_problems(rots) + _slice_problems(kernels, t, ps, opts.box_parity)
    assert probs, f"planted mutant {name} was not caught"


# ---------------------------------------------------------------------------
# slow: corner lights keep their tails (output pixels, not kernels)
# ---------------------------------------------------------------------------

TAIL_H, TAIL_W = 240, 320
TAIL_CREF = 2368          # ps 0.13514: back 183 -> 25, front 199 -> 27 (odd)
TAIL_BINS = (8, 9, 10)    # the bins a spot at radial_frac 0.88 +- K/2 spans


def _corner_lights(rf=0.88):
    cy, cx = (TAIL_H - 1) / 2.0, (TAIL_W - 1) / 2.0
    mr = float(np.hypot(cy, cx))
    th0 = float(np.arctan2(cy, cx))
    pts = []
    for th in (th0, np.pi - th0, -th0, -np.pi + th0):
        pts.append((int(round(cy + rf * mr * np.sin(th))),
                    int(round(cx + rf * mr * np.cos(th)))))
    return pts


def _spot_tail_frac(lum, y, x, K, frac=0.62):
    c = K // 2
    win = lum[y - c:y + c + 1, x - c:x + c + 1].astype(np.float64)
    assert win.shape == (K, K), "light too close to the frame edge for K"
    return _tail_frac(np.maximum(win, 0.0), frac)


def _corner_run(monkeypatch, tmp_path, tmp_path_factory, s, sw_name, crop):
    img = np.zeros((TAIL_H, TAIL_W, 3), dtype=np.float32)
    lights = _corner_lights()
    for y, x in lights:
        img[y, x] = 1.0
    depth = np.full((TAIL_H, TAIL_W), _z(s), dtype=np.float32)
    tap = (TAIL_H // 2, TAIL_W // 2)
    depth[tap[0] - 2:tap[0] + 3, tap[1] - 2:tap[1] + 3] = FOCUS
    npz = _npz(tmp_path_factory, TAIL_CREF, crop=crop)
    res, opts, _k, _r = _capture(monkeypatch, tmp_path, img, depth, npz,
                                 SWITCHES[sw_name])
    return np.asarray(res.output_linear), opts, lights


CORNER_NODES = {
    "back_0p8D": -0.8,
    "back_cap": -(1.0 / FOCUS - 1.0 / 20.0),
    "front_1p0D": 1.0,
}


@pytest.mark.slow
@pytest.mark.parametrize("sw_name", list(SWITCHES))
@pytest.mark.parametrize("where", list(CORNER_NODES))
def test_corner_lights_keep_their_traced_tails(
        monkeypatch, tmp_path, tmp_path_factory, where, sw_name):
    s = CORNER_NODES[where]
    ps = TAIL_W / TAIL_CREF
    lin, opts, lights = _corner_run(monkeypatch, tmp_path, tmp_path_factory,
                                    s, sw_name, crop=False)
    lin_c, _o, _l = _corner_run(monkeypatch, tmp_path, tmp_path_factory,
                                s, sw_name, crop=True)
    t = _tensor_dict(TAIL_CREF)
    if s < 0:
        node = int(np.argmin(np.abs(BACK_DD - (-s)))) + 1
        srcs = [np.asarray(t["kernels"][ri, node]) for ri in TAIL_BINS]
        box = BOX_B
    else:
        j = int(np.argmin(np.abs(FRONT_DD - s)))
        srcs = [np.asarray(t["kernels_front"][ri, j]) for ri in TAIL_BINS]
        box = BOX_F
    K = _K(box, ps)
    want = [_tail_frac(_expected(k, ps, opts.box_parity)) for k in srcs]
    lo, hi = 0.75 * min(want), 1.33 * max(want)
    lum = lin.mean(axis=2)
    lum_c = lin_c.mean(axis=2)
    probs = []
    for (y, x) in lights:
        f = _spot_tail_frac(lum, y, x, K)
        fc = _spot_tail_frac(lum_c, y, x, K)
        if not (lo <= f <= hi):
            probs.append(f"light ({y},{x}): tail {f:.4f} outside [{lo:.4f}, {hi:.4f}]")
        if not fc < 0.3 * min(want):
            probs.append(f"crop mutant light ({y},{x}): tail {fc:.4f} not < "
                         f"{0.3 * min(want):.4f} (check is blind)")
    assert not probs, "\n".join(probs)
