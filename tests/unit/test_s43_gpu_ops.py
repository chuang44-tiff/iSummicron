"""s43: each MLX operation of the edge layers against its CPU version (``_layers.CpuOps``).

``gpu``-marked: run in ``isummicron-gpu`` with ``ISUMMICRON_REQUIRE_GPU=1``.
"""
from __future__ import annotations

import os

import numpy as np
import pytest
from scipy import ndimage as ndi

from summicron.render import _layers

pytestmark = pytest.mark.gpu
H, W = 97, 131


@pytest.fixture(scope="module")
def ops():
    from summicron.render import _engine_gpu

    reason = _engine_gpu.availability()
    if reason is not None:
        if os.environ.get("ISUMMICRON_REQUIRE_GPU") == "1":
            pytest.fail(f"ISUMMICRON_REQUIRE_GPU=1 but the gpu engine is unavailable: {reason}")
        pytest.skip(f"gpu engine unavailable on this machine: {reason}")
    from summicron.render._layers_mlx import MlxOps

    return MlxOps()


def _masks():
    """Site masks: ties (lattices, rings), full, single pixels, edges, one-pixel shapes, random."""
    empty = np.zeros((H, W), bool)
    out = {"full": np.ones((H, W), bool)}
    for name, sl in (("corner", (0, 0)), ("centre", (H // 2, W // 2)), ("row_top", 0), ("row_bottom", H - 1),
                     ("col_left", (slice(None), 0)), ("col_right", (slice(None), W - 1)),
                     ("row_mid", H // 2), ("col_mid", (slice(None), W // 2)), ("block", (slice(0, 9), slice(0, 9)))):
        m = empty.copy()
        m[sl] = True
        out[name] = m
    m = empty.copy()
    m[::6, ::10] = True
    out["lattice"] = m
    m = empty.copy()
    m[::2, ::2] = True
    out["checker"] = m
    yy, xx = np.mgrid[:H, :W]
    out["ring"] = np.abs(np.hypot(yy - H // 2, xx - W // 2) - 30) < .7
    out["diagonal"] = yy == xx
    out["all_but_one"] = ~out["centre"]
    for i, q in enumerate((.001, .05, .5, .95)):
        out[f"random{i}"] = np.random.default_rng(i).random((H, W)) < q
    return out


def _scipy_indices(core):
    return ndi.distance_transform_edt(~core, return_indices=True, return_distances=False)


@pytest.mark.parametrize("name", sorted(_masks()))
def test_nearest_is_scipys_choice_ties_included(ops, name):
    core = _masks()[name]
    for m in (core, core.T, core[::-1, ::-1]):
        want = _scipy_indices(m)
        iy, ix = (ops.host(i) for i in ops.nearest(np.ascontiguousarray(m)))
        np.testing.assert_array_equal(iy, want[0])
        np.testing.assert_array_equal(ix, want[1])


@pytest.mark.parametrize("shape", [(1, 1), (1, 40), (40, 1), (2, 3)])
def test_nearest_on_one_pixel_wide_frames(ops, shape):
    core = np.zeros(shape, bool)
    core.flat[core.size // 2] = True
    want = _scipy_indices(core)
    got = [ops.host(i) for i in ops.nearest(core)]
    np.testing.assert_array_equal(got[0], want[0])
    np.testing.assert_array_equal(got[1], want[1])


def test_nearest_refuses_an_empty_mask_and_donor_keeps_identity(ops):
    empty = np.zeros((H, W), bool)
    with pytest.raises(ValueError, match="empty mask"):
        ops.nearest(empty)
    for got, want in zip(ops.donor(empty, 2), _layers.CPU.donor(empty, 2)):
        np.testing.assert_array_equal(got, want)


@pytest.mark.parametrize("name", ["full", "block", "random2", "random3", "col_left", "ring"])
def test_donors_and_sides_match_the_cpu(ops, name):
    keep = _masks()[name]
    for got, want in zip(ops.donor(keep, 2), _layers.CPU.donor(keep, 2)):
        np.testing.assert_array_equal(got, want)
    D = np.random.default_rng(5).uniform(-1, 1, keep.shape).astype(np.float32)
    flat = np.random.default_rng(6).random(keep.shape) < .7
    for got, want in zip(ops.sides(D, keep, 2, flat), _layers.CPU.sides(D, keep, 2, flat)):
        np.testing.assert_array_equal(ops.host(got), want)


@pytest.mark.parametrize("sigma", [.3, 1.8, 5.0, 30.0])     # 30: radius beyond both sides
def test_gauss(ops, sigma):
    rng = np.random.default_rng(1)
    for a in (rng.uniform(-2, 2, (H, W)).astype(np.float32), _masks()["col_mid"].astype(np.float32),
              np.ones((H, W), np.float32), np.zeros((H, W), np.float32), np.ones((1, 9), np.float32)):
        np.testing.assert_allclose(ops.host(ops.gauss(a, sigma)), _layers.CPU.gauss(a, sigma), rtol=0, atol=2e-6)


@pytest.mark.parametrize("size", [3, 13, 35, 201])          # 201: window beyond both sides
def test_box_of_a_mask(ops, size):
    for name in ("full", "centre", "row_top", "col_right", "random2"):
        f = _masks()[name].astype(np.float32)
        for plane in (f, np.zeros_like(f)):
            got, want = ops.host(ops.box(plane, size)), _layers.CPU.box(plane, size)
            np.testing.assert_allclose(got, want, rtol=0, atol=2e-6)
            exact = np.rint(ndi.uniform_filter(plane.astype(np.float64), size) * size * size)
            np.testing.assert_array_equal(got == 1, exact == size * size)
            np.testing.assert_array_equal(got == 0, exact == 0)


@pytest.mark.parametrize("front", [False, True])
def test_surface_weights_and_focus_term(ops, front):
    nodes = np.array([0, .1, .2, .5, 1.0, 1.4])
    rng = np.random.default_rng(3)
    D = rng.uniform(-2, 2, (H, W)).astype(np.float32)
    D[0] = 0
    D[1, :len(nodes)] = -nodes if front else nodes          # exactly on the nodes
    pma = rng.uniform(0, 3, (H, W, 4)).astype(np.float32)
    take = (D < 0) if front else (D >= 0)
    for d, t in ((D, take), (np.zeros_like(D), np.ones_like(take))):
        w0, f0 = _layers.CPU.surface(pma, d, nodes, front, t)
        w1, f1 = ops.surface(pma, d, nodes, front, t)
        np.testing.assert_allclose(w1, w0, rtol=0, atol=2e-6)
        np.testing.assert_allclose(f1, f0, rtol=0, atol=1e-5)


def test_peel_matches_the_cpu(ops):
    """One cut of a small scene with a thin strap and a subject touching the frame edge."""
    D = np.full((200, 260), 1.0, np.float32)
    D[60:, :90] = 0.0
    D[:, 150:152] = -0.6
    D[120:150, 180:260] = -0.3
    im = np.random.default_rng(9).uniform(0, 2, (*D.shape, 3)).astype(np.float32)
    bw = (im[..., 0] > 1.5).astype(np.float32)
    s0, s1 = {}, {}
    a = _layers.peel(D, im, bw, .4, 1.0, 1.0, s0)
    b = _layers.peel(D, im, bw, .4, 1.0, 1.0, s1, ops)
    assert s0 == s1
    for x, y in zip((*a[0], *a[1]), (*b[0], *b[1])):
        assert x.shape == y.shape and x.dtype == y.dtype
        np.testing.assert_allclose(y, x, rtol=0, atol=2e-6)


def test_gather_planning_on_the_gpu_matches_the_schedule(ops):
    """Tile statistics, joint support and the tiled weight plane against ``_tile_schedule``."""
    from types import SimpleNamespace

    from summicron.render import _engine_gpu as eg
    from summicron.render import _tile_schedule as ts
    from summicron.render import convolve as cv

    mx = ops.xp
    h, w, K = 173, 211, 61
    yy, xx = np.mgrid[:h, :w]
    rf = (np.hypot(yy - 80, xx - 100) / 140).astype(np.float32)
    wedge = np.random.default_rng(2).integers(0, cv.N_ANG, (h, w)).astype(np.int8)
    rc = np.array([.08, .23, .36, .5, .7, .97], np.float32)
    T, tiles = ts.plan_tiles(h, w, K, 130)
    nt, ny, nx = len(tiles), (h + T - 1) // T, (w + T - 1) // T
    ri, lo, hi, wd = eg._compact_basis(rf, rc, tiles, wedge_idx=wedge, T=T)
    g = SimpleNamespace(rilo=mx.array(ri), wlo=mx.array(lo), whi=mx.array(hi), wedge=mx.array(wd))
    bright = np.zeros((h + K - 1, w + K - 1, 3), np.float32)
    stats = ts.assemble_stats([ts.tile_stats_row(rf, wedge, rc, t, bright, K) for t in tiles])
    wmax = eg._gpu_wedge_max(mx, g, range(nt), len(rc), per_tile=True)
    np.testing.assert_array_equal(wmax, stats.wmax)
    sw = np.zeros((h, w), np.float32)
    sw[30:31, :] = .5           # one row, one pixel column and a block: partial tiles
    sw[:, 7] = 1
    sw[100:, 150:] = .2
    for plane in (sw, np.zeros_like(sw), np.ones_like(sw)):
        g_sw = eg._gpu_tiles(mx, plane, ny, nx, T)
        np.testing.assert_array_equal(np.array(g_sw), eg.to_tiles(plane, ny, nx, T))
        live = np.flatnonzero(np.array(mx.any(g_sw != 0, axis=(1, 2))))
        got = eg._gpu_wedge_max(mx, g, live, len(rc), nz=g_sw != 0) > 0
        want = np.logical_or.reduce([ts.joint_support_row(stats, i, plane[t[0]:t[1], t[2]:t[3]], rf, wedge, rc, t)
                                     for i, t in enumerate(tiles)])
        np.testing.assert_array_equal(got, want[:, :cv.N_ANG])
        np.testing.assert_array_equal(got.any(axis=1), want[:, cv.N_ANG])
