"""s37 tier A audit r3: the render path consumes the tensor's OWN back grid (v3).

The audit found no s37 test calling ``convolve.render`` on a v3 grid: a mutant that
swapped the tensor's ``object_distances_m`` for ``ray_kernel.OBJECT_DISTANCES_M`` (the
0.5.3 geometric grid) left every s37 test green. Three inline consumers in
``summicron/render/convolve.py`` read the grid: the ``np.interp(depth_m, od, ratios)``
defocus map, ``compute_slab_weights(depth_m, od)`` and the Q2c-b front label block
(``_od_b`` / ``_x_b``, inline, not callable; covered here through the render).

Method (tests only, tiny synthetic schema-2 tensor, box 15 back / 31 front):

* The tensor dict is hand-built (the loader's E10 rule wants a 183 px front box, far too big
  for a fast render); the render reads only these keys.
* GRID INVARIANCE: a plane on a node (or a fixed fraction between two nodes) renders to
  the same bytes on any strictly increasing grid when the plane is moved with it; this
  fails if any consumer reads a hard-coded grid instead of ``tensor["object_distances_m"]``.
* NEGATIVE CONTROL: swapping the grid for ``OBJECT_DISTANCES_M`` changes the render.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tests" / "fixtures"))

from summicron.psf_model import ray_kernel as rk  # noqa: E402

import synthetic_tensor_v2 as stv  # noqa: E402

FOCUS = 0.7
N = 32
BOX_B = 15
BOX_F = 31
R, D = 12, 11
# R1: the 10 back nodes in diopters behind 0.7 m; the last is the 20 m cap
BACK_DD = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.0 / FOCUS - 1.0 / 20.0])
V3_OD = np.concatenate(([FOCUS], 1.0 / (1.0 / FOCUS - BACK_DD)))
FRONT_DD = stv.FRONT_DIOPTERS


def _gauss(size, cy, cx, sy, sx):
    ys = np.arange(size, dtype=np.float64) - cy
    xs = np.arange(size, dtype=np.float64) - cx
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.exp(-(yy * yy / (2 * sy * sy) + xx * xx / (2 * sx * sx)))


def _back_kernels():
    k = np.zeros((R, D, BOX_B, BOX_B))
    c = BOX_B // 2
    k[:, 0, c, c] = 1.0
    for r in range(R):
        for d in range(1, D):                      # distinct per node and bin
            g = _gauss(BOX_B, c + d % 3 - 1, c - d % 2,
                       0.9 + 0.16 * d + 0.03 * r, 1.2 + 0.11 * d + 0.02 * r)
            k[r, d] = g / g.sum()
    return k.astype(np.float32)


def _front_kernels():
    F = len(FRONT_DD)
    k = np.zeros((R, F, BOX_F, BOX_F))
    c = BOX_F // 2
    for r in range(R):
        for j in range(F):
            g = _gauss(BOX_F, c + 3 + j % 3, c - 4 - j % 2, 1.8 + 0.3 * j + 0.05 * r, 2.4 + 0.2 * j)
            g = g + 0.5 * _gauss(BOX_F, c - 5 - j % 3, c + 4 + j % 2, 2.4 + 0.2 * j, 1.8 + 0.3 * j)
            g = g + 0.02 * _gauss(BOX_F, c, c, 9.0, 9.0)
            k[r, j] = g / g.sum()
    return k.astype(np.float32)


def _v3_dict():
    """The dict ``load_tensor`` hands to render (hand-built: the loader's E10 rule needs a
    183 px front box, far too big for a fast render test; the render reads only these keys)."""
    od_front = 1.0 / (1.0 / FOCUS + np.asarray(FRONT_DD, dtype=np.float64))
    ratios = np.linspace(0.0, 1.0, D)
    return {
        "kernels": _back_kernels(),
        "radial_edges": np.linspace(0.0, 1.0, R + 1),
        "defocus_ratios": ratios,
        "object_distances_m": V3_OD.copy(),
        "back_diopters": BACK_DD.copy(),
        "corpus_ref_long_edge": np.int64(N),         # pix_scale 1: kernels not resampled
        "focus_distance_m": np.array(FOCUS),
        "schema_version": "2.0",
        "front": {
            "kernels": _front_kernels(),
            "signed_diopters": np.asarray(FRONT_DD, dtype=np.float64),
            "object_distances_m": od_front,
            "labels": rk.front_labels_from_back_curve(V3_OD, ratios, FOCUS, FRONT_DD),
            "box": BOX_F,
        },
    }


@pytest.fixture(scope="module")
def tensor():
    return _v3_dict()


@pytest.fixture(scope="module")
def image():
    rng = np.random.default_rng(37)
    img = rng.uniform(0.25, 0.45, size=(N, N, 3)).astype(np.float32)
    img[10:13, 12:15] = 0.9                            # a small light, so kernels show
    img[20:22, 8:10] = 0.8
    return img


def _with_grid(t, od):
    out = dict(t)
    out["object_distances_m"] = np.asarray(od, dtype=np.float64)
    return out


def _render(t, img, depth, *, front=False):
    from summicron.render import convolve as cv

    depth = np.asarray(depth, dtype=np.float32)
    kw = {}
    if front:
        kw = dict(front_focus=True, front_mask=depth < np.float32(FOCUS))
    out, _ = cv.render(img, t, depth_m=depth, **kw)
    return np.asarray(out)


def _plane(z):
    return np.full((N, N), z, dtype=np.float32)


def _between(od, k, f):
    return od[k] + f * (od[k + 1] - od[k])


def _alt_grid():
    """A different strictly increasing grid with the same 0.7 m focus, 20 m far node."""
    g = np.geomspace(FOCUS, 20.0, D)
    g[1:-1] *= np.linspace(1.0, 1.0, D - 2)
    return np.sort(g + np.linspace(0.0, 0.25, D) * np.sin(np.linspace(0, np.pi, D)))


def test_v3_tensor_loads_with_its_own_grid(tensor):
    np.testing.assert_allclose(tensor["object_distances_m"], V3_OD, rtol=0, atol=1e-12)
    assert not np.allclose(V3_OD, rk.OBJECT_DISTANCES_M)
    assert tensor["kernels"].shape[:2] == (R, D)
    np.testing.assert_allclose(1.0 / V3_OD[0] - 1.0 / V3_OD[1:], BACK_DD, atol=1e-12)


def _alt_grid_keep_first_node():
    """A second increasing grid that shares 0.7 m, the first back node (0.1 D) and 20 m."""
    g = V3_OD.copy()
    g[2:-1] = 0.5 * (g[2:-1] + np.geomspace(g[1], g[-1], D - 1)[1:-1])
    assert np.all(np.diff(g) > 0)
    return g


@pytest.mark.parametrize("k,f", [(1, 0.0), (4, 0.0), (7, 0.0), (10, 0.0),
                                 (0, 0.5), (3, 0.25), (8, 0.75)])
def test_back_render_is_grid_invariant(tensor, image, k, f):
    """dmap interp and slab weights read the tensor's grid: moving the plane with the
    grid leaves the render unchanged, so no consumer may use a hard-coded grid. The
    planes sit on a v3 node (f = 0) or a fixed fraction between two nodes."""
    alt = _alt_grid()
    assert np.all(np.diff(alt) > 0) and alt[0] == FOCUS and alt[-1] == pytest.approx(20.0)
    za = _plane(V3_OD[k] if f == 0.0 else _between(V3_OD, k, f))
    zb = _plane(alt[k] if f == 0.0 else _between(alt, k, f))
    a = _render(_with_grid(tensor, V3_OD), image, za)
    b = _render(_with_grid(tensor, alt), image, zb)
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-6)


def test_mixed_depth_map_is_grid_invariant(tensor, image):
    """Rows on every node and a half-way column block in one frame (mixed slabs)."""
    alt = _alt_grid()

    def build(g):
        depth = np.empty((N, N), dtype=np.float32)
        for i in range(N):
            depth[i] = g[min(i * D // N, D - 1)]
        depth[:, N // 2:] = _between(g, 4, 0.5)
        return depth

    a = _render(_with_grid(tensor, V3_OD), image, build(V3_OD))
    b = _render(_with_grid(tensor, alt), image, build(alt))
    np.testing.assert_allclose(a, b, rtol=0, atol=2e-6)


@pytest.mark.parametrize("k", [2, 5, 8])
def test_swapping_in_the_0_5_3_grid_changes_the_render(tensor, image, k):
    """The mutant: the tensor's grid replaced by ray_kernel.OBJECT_DISTANCES_M while the
    plane stays on the v3 node. The render must NOT be the same."""
    z = _plane(V3_OD[k])
    ok = _render(tensor, image, z)
    bad = _render(_with_grid(tensor, rk.OBJECT_DISTANCES_M), image, z)
    assert np.abs(ok - bad).max() > 1e-3


def _front_scene():
    depth = np.full((N, N), FOCUS, dtype=np.float32)
    # front columns on +0.04 D (between the delta and the first node), +0.1 D, +0.4 D, +1.0 D
    for col, dd in ((slice(3, 7), 0.04), (slice(9, 13), 0.1),
                    (slice(15, 19), 0.4), (slice(21, 25), 1.0)):
        depth[6:26, col] = 1.0 / (1.0 / FOCUS + dd)
    return depth


@pytest.mark.slow
def test_front_labels_follow_the_tensors_back_grid(tensor, image):
    """Q2c-b (inline in convolve.render, not callable, so covered here): the front snap
    alpha uses the BACK curve of the tensor's own grid at the pixel's |dD|. A grid that
    shares the first back node (0.1 D -> label 0.1) leaves a front-only scene unchanged;
    the 0.5.3 grid (0.1 D -> label ~0.02) changes it."""
    depth = _front_scene()
    base = _render(tensor, image, depth, front=True)
    same = _render(_with_grid(tensor, _alt_grid_keep_first_node()), image, depth, front=True)
    np.testing.assert_allclose(base, same, rtol=0, atol=2e-6)
    bad = _render(_with_grid(tensor, rk.OBJECT_DISTANCES_M), image, depth, front=True)
    assert np.abs(base - bad).max() > 1e-3
    off = _render(tensor, image, depth, front=False)
    assert np.abs(base - off)[6:26, 3:25].max() > 1e-3          # the front pass did run


def test_front_labels_stored_equal_production_helper(tensor):
    """The labels the tensor carries are ``rk.front_labels_from_back_curve`` on its own grid
    (the production function the inline Q2c-b block mirrors): +0.1..+0.4 D -> 0.1..0.4."""
    want = rk.front_labels_from_back_curve(
        tensor["object_distances_m"], tensor["defocus_ratios"], FOCUS, FRONT_DD)
    np.testing.assert_array_equal(np.asarray(tensor["front"]["labels"]), want)
    np.testing.assert_allclose(want[:4], [0.1, 0.2, 0.3, 0.4], atol=1e-12)
