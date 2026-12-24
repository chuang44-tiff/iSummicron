"""s37 B1 (locked-spec-s37-blend.md §2.1, §3.1): ``back_blend="tent"``.

Diopter tents on both sides of the focus plus the R10.2 diopter-knee identity
snap, behind the API-only switch ``RenderOptions.back_blend`` /
``render(back_blend=)`` (default "legacy").

Closed forms are written independently in this file (``np.interp`` of a one-hot
column over the diopter nodes, float64) and fed the same depth array as the
code under test. Node grids come from the R1 literals or from the shipped
0.5.3 grid; nothing here reads ``runs/``.
"""
from __future__ import annotations

import ast
import dataclasses
import inspect
import tracemalloc
from pathlib import Path

import numpy as np
import pytest

from summicron.psf_model import ray_kernel as rk
from summicron.render import _front as fr
from summicron.render import convolve as cv
from summicron.render.api import RenderOptions
from tests.fixtures import tolerance as tol
from tests.fixtures.synthetic_tensor_v2 import FRONT_DIOPTERS

ROOT = Path(__file__).resolve().parents[2]
FOCUS = 0.7
# R1: the 10 traced back nodes behind the 0.7 m focus, in diopters (last = 20 m cap).
BACK_DD = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.0 / FOCUS - 1.0 / 20.0])
V3_OD = np.concatenate(([FOCUS], 1.0 / (1.0 / FOCUS - BACK_DD)))
V2_OD = np.asarray(rk.OBJECT_DISTANCES_M, dtype=np.float64)
R1_LITERAL = np.array(
    [0.7, 0.7527, 0.8140, 0.8861, 0.9722, 1.0769, 1.2069, 1.5909, 2.3333, 4.375, 20.0])
FRONT_OD = 1.0 / (1.0 / FOCUS + np.asarray(FRONT_DIOPTERS, dtype=np.float64))
OD_F_WF = np.concatenate(([FOCUS], FRONT_OD))      # [focus, f1..fF]
GRIDS = {"v3": V3_OD, "v2": V2_OD}


# ---------------------------------------------------------------------------
# independent closed forms (float64; np.interp of a one-hot column)
# ---------------------------------------------------------------------------

def closed_back(z, od):
    od = np.asarray(od, dtype=np.float64)
    n = 1.0 / od[0] - 1.0 / od
    x = np.clip(1.0 / od[0] - 1.0 / np.maximum(np.asarray(z, dtype=np.float64), 1e-6),
                0.0, n[-1])
    eye = np.eye(len(n))
    return np.stack([np.interp(x, n, eye[k]) for k in range(len(n))])


def closed_front(z, od_f):
    """Hats over the front nodes; ``od_f`` = [focus, f1..fF] (float32 nodes, as
    ``_front_grid`` holds them)."""
    od_f = np.asarray(od_f, dtype=np.float32).astype(np.float64)
    n = 1.0 / od_f - 1.0 / od_f[0]
    x = np.clip(1.0 / np.maximum(np.asarray(z, dtype=np.float64), 1e-6) - 1.0 / od_f[0],
                0.0, n[-1])
    eye = np.eye(len(n))
    return np.stack([np.interp(x, n, eye[k]) for k in range(len(n))])


def _z_from_x(x, od0=FOCUS):
    """Object distance whose diopter offset behind (x > 0) the focus is x."""
    with np.errstate(divide="ignore"):
        return 1.0 / (1.0 / od0 - np.asarray(x, dtype=np.float64))


def _wt(z, od):
    return cv.compute_slab_weights_tent(np.asarray(z), np.asarray(od))


def _front_rows(z, front=None):
    z = np.asarray(z, dtype=np.float32)
    front = np.ones(z.shape, bool) if front is None else front
    part = fr.TentFrontPartition(z, front, OD_F_WF)
    return np.stack([part.row(j) for j in range(len(OD_F_WF))]), part


# ---------------------------------------------------------------------------
# grids
# ---------------------------------------------------------------------------

def test_grids_are_the_r1_literals():
    np.testing.assert_allclose(V3_OD, R1_LITERAL, rtol=0, atol=6e-4)
    assert len(V3_OD) == len(V2_OD) == 11


# ---------------------------------------------------------------------------
# back weights: closed form
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("grid", ["v3", "v2"])
def test_back_one_hot_at_every_node_and_half_half_at_midpoints(grid):
    od = GRIDS[grid]
    n = 1.0 / od[0] - 1.0 / od
    z = od.reshape(1, -1)                                  # float64 depth at the nodes
    w = _wt(z, od)[:, 0, :]
    np.testing.assert_allclose(w, np.eye(len(od)), rtol=0, atol=1e-6)
    mid = _z_from_x((n[1:] + n[:-1]) / 2).reshape(1, -1)
    wm = _wt(mid, od)[:, 0, :]
    for k in range(len(od) - 1):
        assert abs(wm[k, k] - 0.5) <= 1e-6 and abs(wm[k + 1, k] - 0.5) <= 1e-6
        assert abs(wm[:, k].sum() - 1.0) <= 1e-6


@pytest.mark.parametrize("grid", ["v3", "v2"])
def test_back_matches_closed_form_sum_one_two_rows(grid):
    od = GRIDS[grid]
    n = 1.0 / od[0] - 1.0 / od
    rng = np.random.default_rng(37)
    x = rng.uniform(-0.05, n[-1] + 0.1, size=10_000)       # signed dD behind, past the cap
    z = _z_from_x(np.minimum(x, 1.0 / od[0] - 1e-4)).reshape(1, -1)
    w = _wt(z, od)
    ref = closed_back(z, od)
    np.testing.assert_allclose(w[:, 0, :], ref[:, 0, :], rtol=0, atol=1e-6)
    np.testing.assert_allclose(w.sum(axis=0), 1.0, rtol=0, atol=1e-6)
    assert (np.count_nonzero(w > 1e-6, axis=0) <= 2).all()


def test_back_is_continuous_at_zero_and_across_nodes():
    x = np.linspace(0.0, 0.45, 4001)
    w = _wt(_z_from_x(x).reshape(1, -1), V3_OD)[:, 0, :]
    # slope bound: weights change by <= dx / (0.1 D node spacing) per step
    assert np.abs(np.diff(w, axis=1)).max() <= (x[1] - x[0]) / 0.1 * 1.05 + 1e-6
    # +0.05 D behind is half delta, half node 1; z at or below the focus is the delta
    half = _wt(np.array([[_z_from_x(0.05)]]), V3_OD)[:, 0, 0]
    assert abs(half[0] - 0.5) <= 1e-6 and abs(half[1] - 0.5) <= 1e-6
    below = _wt(np.array([[FOCUS * 0.8]]), V3_OD)[:, 0, 0]
    np.testing.assert_allclose(below, np.eye(11)[0], atol=1e-6)


@pytest.mark.parametrize("grid", ["v3", "v2"])
def test_back_clamps_and_nonfinite(grid):
    od = GRIDS[grid]
    D = len(od)
    z = np.array([[0.1, 0.0, -3.0, -np.inf, od[0], 1e4, np.inf, np.nan]])
    w = _wt(z, od)[:, 0, :]
    for i in (0, 1, 2, 3, 4):                              # z <= od[0]: the delta
        np.testing.assert_allclose(w[:, i], np.eye(D)[0], atol=1e-6)
    for i in (5, 6):                                       # past the cap: the far node
        np.testing.assert_allclose(w[:, i], np.eye(D)[-1], atol=1e-6)
    assert (w[:, 7] == 0.0).all()                          # NaN: all rows 0 ...
    leg = cv.compute_slab_weights(z.astype(np.float32), od)[:, 0, 7]
    assert (leg == 0.0).all()                              # ... as legacy (F11)
    assert np.isfinite(w).all()


def test_back_float32_depth_and_dtype():
    z = np.full((3, 4), 1.2, dtype=np.float32)
    w = _wt(z, V3_OD)
    assert w.dtype == np.float32 and w.shape == (11, 3, 4)
    ref = closed_back(z, V3_OD)
    np.testing.assert_allclose(w, ref[:, :, :].reshape(11, 3, 4), atol=1e-6)


def test_back_legacy_weights_unchanged():
    rng = np.random.default_rng(5)
    z = rng.uniform(0.5, 25.0, size=(20, 30)).astype(np.float32)
    a = cv.compute_slab_weights(z, V3_OD)
    b = cv.compute_slab_weights(z.copy(), V3_OD.copy())
    assert np.array_equal(a, b)
    assert not np.array_equal(a, _wt(z, V3_OD))


# ---------------------------------------------------------------------------
# front partition
# ---------------------------------------------------------------------------

def test_front_one_hot_midpoints_sum_and_closed_form():
    nf = 1.0 / OD_F_WF - 1.0 / OD_F_WF[0]
    z_nodes = OD_F_WF.reshape(1, -1)
    rows, _ = _front_rows(z_nodes)
    np.testing.assert_allclose(rows[:, 0, :], np.eye(len(OD_F_WF)), atol=1e-6)
    xm = (nf[1:] + nf[:-1]) / 2
    zm = (1.0 / (1.0 / OD_F_WF[0] + xm)).reshape(1, -1)
    rm, _ = _front_rows(zm)
    for j in range(len(OD_F_WF) - 1):
        assert abs(rm[j, 0, j] - 0.5) <= 1e-6 and abs(rm[j + 1, 0, j] - 0.5) <= 1e-6
    rng = np.random.default_rng(3)
    zr = (1.0 / (1.0 / OD_F_WF[0] + rng.uniform(0, nf[-1], 10_000))).reshape(1, -1)
    zr = np.maximum(zr.astype(np.float32), np.float32(OD_F_WF[-1]))
    rr, _ = _front_rows(zr)
    np.testing.assert_allclose(rr, closed_front(zr, OD_F_WF), rtol=0, atol=1e-6)
    np.testing.assert_allclose(rr.sum(axis=0), 1.0, rtol=0, atol=1e-6)
    assert (np.count_nonzero(rr > 1e-6, axis=0) <= 2).all()


def test_front_continuous_at_zero_and_clamped_last_node():
    # +0.05 D in front: half the delta, half front node 1 (mirror of the back side)
    z = np.array([[1.0 / (1.0 / FOCUS + 0.05)]], dtype=np.float32)
    rows, _ = _front_rows(z)
    assert abs(rows[0, 0, 0] - 0.5) <= 1e-6 and abs(rows[1, 0, 0] - 0.5) <= 1e-6
    # Q3: past +2.0 D the caller clamps to the nearest node: that node gets weight 1
    zc = np.array([[OD_F_WF[-1]]], dtype=np.float32)
    rows, _ = _front_rows(zc)
    np.testing.assert_allclose(rows[:, 0, 0], np.eye(len(OD_F_WF))[-1], atol=1e-6)


def test_front_inactive_and_nan_rows_are_zero():
    z = np.array([[0.6, 0.6, np.nan]], dtype=np.float32)
    front = np.array([[True, False, True]])
    rows, _ = _front_rows(z, front)
    assert (rows[:, 0, 1] == 0.0).all() and (rows[:, 0, 2] == 0.0).all()
    assert abs(rows[:, 0, 0].sum() - 1.0) <= 1e-6


def test_tent_front_partition_is_lazy_and_not_heavier():
    rng = np.random.default_rng(1)
    h, w = 120, 160
    z = (1.0 / (1.0 / FOCUS + rng.uniform(0.0, 1.9, (h, w)))).astype(np.float32)
    front = rng.random((h, w)) < 0.5
    _, tent = _front_rows(z, front)
    leg = fr.FrontPartition(z, front, OD_F_WF)
    assert isinstance(tent, fr.FrontPartition)
    assert fr._weights_f32(tent) is tent and not isinstance(fr._weights_f32(tent), np.ndarray)
    assert tent.shape == leg.shape and len(tent) == len(leg) and tent.ndim == 3
    assert tent.dtype == np.float32 and tent.row(2).shape == (h, w)

    def resident(p):
        # per-pixel planes (the node tables are 12 numbers either way)
        return sum(v.nbytes for v in vars(p).values()
                   if isinstance(v, np.ndarray) and v.ndim == 2)

    leg.row(0)
    tent.row(0)
    assert resident(tent) <= resident(leg)
    # the one-row-read tracemalloc peak is not above the legacy row read
    peaks = []
    for p in (leg, tent):
        p.row(1)
        tracemalloc.start()
        p.row(5)
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    assert peaks[1] <= peaks[0]
    stack = np.asarray(tent)
    assert stack.shape == (len(OD_F_WF), h, w)
    np.testing.assert_array_equal(stack[3], tent.row(3))
    np.testing.assert_array_equal(tent[4], tent.row(4))
    with pytest.raises(IndexError):
        tent.row(len(OD_F_WF))


def test_back_weights_peak_not_above_legacy():
    rng = np.random.default_rng(2)
    z = rng.uniform(0.6, 25.0, size=(768, 1024)).astype(np.float32)
    peaks = []
    for fn in (cv.compute_slab_weights, cv.compute_slab_weights_tent):
        fn(z[:32, :32], V3_OD)
        tracemalloc.start()
        out = fn(z, V3_OD)
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
        del out
    assert peaks[1] <= peaks[0], peaks


# ---------------------------------------------------------------------------
# the knee and the snap
# ---------------------------------------------------------------------------

def _signed(back_dd=None):
    sg = {"focus_index": 10}
    if back_dd is not None:
        sg["back_diopters"] = np.asarray(back_dd, dtype=np.float64)
    return {"signed": sg}


def test_knee_discriminator():
    kb, kf = cv._tent_knees(_signed(BACK_DD), V3_OD, OD_F_WF)
    assert kb == pytest.approx(0.1, abs=1e-12) and kf == pytest.approx(0.1, abs=1e-12)
    # no signed.back_diopters (v1, v2, hand-built): fixed 0.10
    assert cv._tent_knees(_signed(), V2_OD, OD_F_WF) == (cv.D_KNEE_DIOPTERS_V12,) * 2
    assert cv._tent_knees({}, V2_OD) == (0.10, 0.10)
    assert cv.D_KNEE_DIOPTERS_V12 == 0.10
    # custom grid: first back node 0.05 D, first front node 0.07 D -> the knee follows the file
    od_c = np.concatenate(([FOCUS], 1.0 / (1.0 / FOCUS - np.array([0.05, 0.2, 0.4]))))
    od_fc = np.array([FOCUS, 1.0 / (1.0 / FOCUS + 0.07), 0.4])
    kb, kf = cv._tent_knees(_signed([0.05, 0.2, 0.4]), od_c, od_fc)
    assert kb == pytest.approx(0.05, abs=1e-12) and kf == pytest.approx(0.07, abs=1e-12)


@pytest.mark.parametrize("sign", [+1, -1])
def test_v3_delta_weight_and_alpha_vanish_from_the_first_node(sign):
    kb, kf = cv._tent_knees(_signed(BACK_DD), V3_OD, OD_F_WF)
    dd = np.array([0.1, 0.12, 0.2, 0.5, 1.0, 1.3])
    if sign > 0:      # behind
        z = _z_from_x(dd).reshape(1, -1)
        w0 = _wt(z, V3_OD)[0, 0, :]
        alpha = cv._tent_knee_alpha(np.maximum(1.0 / FOCUS - 1.0 / z, 0.0), kb)[0]
    else:             # in front (up to the Q3 clamp)
        z = np.maximum((1.0 / (1.0 / FOCUS + dd)).astype(np.float32),
                       np.float32(OD_F_WF[-1])).reshape(1, -1)
        rows, _ = _front_rows(z)
        w0 = rows[0, 0, :]
        dp = np.maximum(1.0 / z.astype(np.float64) - 1.0 / FOCUS, 0.0)
        alpha = cv._tent_knee_alpha(dp, kf)[0]
    assert (w0 <= 1e-6).all() and (alpha <= 1e-6).all()


def test_v3_sharp_fraction_at_005():
    kb, kf = cv._tent_knees(_signed(BACK_DD), V3_OD, OD_F_WF)
    z = _z_from_x(0.05).reshape(1, 1)
    a = cv._tent_knee_alpha(np.maximum(1.0 / FOCUS - 1.0 / z, 0.0), kb)[0, 0]
    w0 = _wt(z, V3_OD)[0, 0, 0]
    assert a + (1 - a) * w0 == pytest.approx(0.75, abs=1e-6)
    zf = np.array([[1.0 / (1.0 / FOCUS + 0.05)]], dtype=np.float32)
    rows, _ = _front_rows(zf)
    af = cv._tent_knee_alpha(np.maximum(1.0 / zf.astype(np.float64) - 1.0 / FOCUS, 0.0), kf)[0, 0]
    assert af + (1 - af) * rows[0, 0, 0] == pytest.approx(0.75, abs=1e-6)


def test_v2_under_tent_alpha_zero_from_01_delta_stays_to_node_one():
    kb, _ = cv._tent_knees(_signed(), V2_OD)
    assert kb == 0.10
    dd = np.array([0.1, 0.2, 0.3, 0.4])                    # first v2 back node is 0.407 D
    z = _z_from_x(dd).reshape(1, -1)
    assert (cv._tent_knee_alpha(1.0 / FOCUS - 1.0 / z, kb)[0] <= 1e-6).all()
    w0 = _wt(z, V2_OD)[0, 0, :]
    assert (w0 > 0.0).all()                                # O-4b: the grid's nature
    assert w0[0] == pytest.approx(1.0 - 0.1 / (1 / FOCUS - 1 / V2_OD[1]), abs=1e-6)


# ---------------------------------------------------------------------------
# polarity / construction probes (each must FAIL the closed form)
# ---------------------------------------------------------------------------

def test_wrong_polarity_probes_fail_the_closed_form():
    od = V3_OD
    n = 1.0 / od[0] - 1.0 / od
    x = np.array([0.03, 0.05, 0.15, 0.35, 0.7])
    z = _z_from_x(x).reshape(1, -1)
    ok = _wt(z, od)[:, 0, :]
    np.testing.assert_allclose(ok, closed_back(z, od)[:, 0, :], atol=1e-6)
    # (a) flipped dD sign: a tent built from x -> -x collapses to the delta
    flipped = closed_back(_z_from_x(-x).reshape(1, -1), od)[:, 0, :]
    assert np.abs(ok - flipped).max() > 0.1
    # (b) tent built in metres (the legacy axis) is not the diopter tent
    mw = np.stack([np.interp(z[0], od, np.eye(len(od))[k]) for k in range(len(od))])
    assert np.abs(ok - mw).max() > 0.05
    # (c) back-only tents: the front partition stays on its legacy smoothsteps
    zf = np.array([[1.0 / (1.0 / FOCUS + 0.15)]], dtype=np.float32)
    leg = fr.FrontPartition(zf, np.ones(zf.shape, bool), OD_F_WF).row(0)[0, 0]
    tent = fr.TentFrontPartition(zf, np.ones(zf.shape, bool), OD_F_WF).row(0)[0, 0]
    assert abs(float(leg) - float(tent)) > 0.05            # legacy keeps delta weight at 0.15 D
    assert n[1] == pytest.approx(0.1)


# ---------------------------------------------------------------------------
# AST: where weights are built
# ---------------------------------------------------------------------------

def test_weights_are_built_only_in_render():
    files = {p.name: p for p in (ROOT / "summicron" / "render").glob("*.py")}
    names = ("compute_slab_weights", "compute_slab_weights_tent",
             "FrontPartition", "TentFrontPartition")
    for fname, path in files.items():
        tree = ast.parse(path.read_text())
        for fn in [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]:
            calls = {c.func.id if isinstance(c.func, ast.Name) else getattr(c.func, "attr", "")
                     for c in ast.walk(fn) if isinstance(c, ast.Call)}
            hit = calls & set(names)
            if not hit:
                continue
            if fname == "convolve.py":
                assert fn.name == "render", (fname, fn.name, hit)
            elif fname == "_front.py":
                assert fn.name in ("__init__", "row", "front_slab_weights"), (fname, fn.name, hit)
            else:
                raise AssertionError(f"{fname}:{fn.name} builds weights: {hit}")
    for eng in ("_engine_tiled.py", "_engine_gpu.py", "_tile_schedule.py", "_layered_composite.py"):
        src = (ROOT / "summicron" / "render" / eng).read_text()
        assert "compute_slab_weights" not in src and "FrontPartition(" not in src, eng


# ---------------------------------------------------------------------------
# validation
# ---------------------------------------------------------------------------

def _mini_args():
    return np.zeros((8, 8, 3), np.uint8), _tensor(w=8)


@pytest.mark.parametrize("bad", ["Tent", "", "linear", None, 1, 0.5, b"tent", ["tent"], True])
def test_bad_back_blend_values(bad):
    with pytest.raises(ValueError, match=r"^back_blend must be 'legacy' or 'tent'$"):
        RenderOptions(image_path=Path("x.png"), back_blend=bad)
    with pytest.raises(ValueError, match=r"^back_blend must be 'legacy' or 'tent'$"):
        cv.render(*_mini_args(), depth_m=np.full((8, 8), 1.0, np.float32), back_blend=bad)


def test_valid_back_blend_values_and_defaults():
    assert RenderOptions(image_path=Path("x.png")).back_blend == "tent"   # s37 REPIN flip (R15.1)
    assert RenderOptions(image_path=Path("x.png"), back_blend="tent").back_blend == "tent"
    assert inspect.signature(cv.render).parameters["back_blend"].default == "legacy"
    f = {f.name for f in dataclasses.fields(RenderOptions)}
    assert "back_blend" in f and "wedge_blend" in f
    assert RenderOptions(image_path=Path("x.png")).wedge_blend == "linear"               # s44
    assert inspect.signature(cv.render).parameters["wedge_blend"].default == "legacy"


# ---------------------------------------------------------------------------
# render-level: tiny synthetic v3-grid scene (64 x 48)
# ---------------------------------------------------------------------------

BOX_B, BOX_F = 15, 31
R, D = 12, 11
W_, H_ = 64, 48


def _gauss(size, cy, cx, sy, sx):
    ys = np.arange(size, dtype=np.float64) - cy
    xs = np.arange(size, dtype=np.float64) - cx
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.exp(-(yy * yy / (2 * sy * sy) + xx * xx / (2 * sx * sx)))


def _tensor(od=V3_OD, v3=True, w=W_):
    k = np.zeros((R, D, BOX_B, BOX_B))
    c = BOX_B // 2
    k[:, 0, c, c] = 1.0
    for r in range(R):
        for d in range(1, D):
            g = _gauss(BOX_B, c + d % 3 - 1, c - d % 2,
                       0.9 + 0.16 * d + 0.03 * r, 1.2 + 0.11 * d + 0.02 * r)
            k[r, d] = g / g.sum()
    kf = np.zeros((R, len(FRONT_DIOPTERS), BOX_F, BOX_F))
    c = BOX_F // 2
    for r in range(R):
        for j in range(len(FRONT_DIOPTERS)):
            g = _gauss(BOX_F, c + 3 + j % 3, c - 4 - j % 2, 1.8 + 0.3 * j + 0.05 * r, 2.4 + 0.2 * j)
            g = g + 0.5 * _gauss(BOX_F, c - 5 - j % 3, c + 4 + j % 2, 2.4 + 0.2 * j, 1.8 + 0.3 * j)
            kf[r, j] = g / g.sum()
    ratios = np.linspace(0.0, 1.0, D)
    t = {
        "kernels": k.astype(np.float32),
        "radial_edges": np.linspace(0.0, 1.0, R + 1),
        "defocus_ratios": ratios,
        "object_distances_m": np.asarray(od, dtype=np.float64).copy(),
        "corpus_ref_long_edge": np.int64(w),          # pix_scale 1: kernels not resampled
        "focus_distance_m": np.array(FOCUS),
        "schema_version": "2.0",
        "front": {
            "kernels": kf.astype(np.float32),
            "signed_diopters": np.asarray(FRONT_DIOPTERS, dtype=np.float64),
            "object_distances_m": FRONT_OD.copy(),
            "labels": rk.front_labels_from_back_curve(np.asarray(od), ratios, FOCUS, FRONT_DIOPTERS),
            "box": BOX_F,
        },
    }
    if v3:
        t["signed"] = {"back_diopters": BACK_DD.copy(), "focus_index": 10}
    return t


def _scene(w=W_, h=H_):
    rng = np.random.default_rng(37)
    img = rng.uniform(0.25, 0.45, size=(h, w, 3)).astype(np.float32)
    img[h // 5:h // 5 + 3, w // 5:w // 5 + 3] = 0.9
    img[h * 5 // 8:h * 5 // 8 + 2, w * 5 // 8:w * 5 // 8 + 2] = 0.8
    # receding plane: from 0.45 m (front) through the focus to 12 m
    dd = np.linspace(-0.6, 1.3, w)[None, :] + 0.0 * np.arange(h)[:, None]
    depth = (1.0 / (1.0 / FOCUS - dd)).astype(np.float32)
    return img, depth


def _render(tensor, img, depth, **kw):
    msgs: list[str] = []
    stats: dict = {}
    mask = depth < np.float32(FOCUS)
    out, lin = cv.render(img, tensor, depth_m=depth, front_focus=True, front_mask=mask,
                         on_progress=msgs.append, stats=stats, **kw)
    return np.asarray(out), np.asarray(lin), msgs, stats


@pytest.fixture(scope="module")
def scene():
    return _scene()


@pytest.fixture(scope="module")
def legacy_render(scene):
    img, depth = scene
    return _render(_tensor(), img, depth)


@pytest.mark.slow
def test_render_mini_legacy_keyword_is_byte_identical():
    """Fast legacy proof on a 24 x 16 scene (the 64 x 48 one is slow)."""
    img, depth = _scene(24, 16)
    t = _tensor(w=24)
    a = _render(t, img, depth)
    b = _render(t, img, depth, back_blend="legacy")
    assert a[1].tobytes() == b[1].tobytes() and a[2] == b[2]
    assert a[3]["knee_ratio"] == cv.D_KNEE_LAYERED and "knee_diopters" not in a[3]


@pytest.mark.slow
def test_render_legacy_keyword_is_byte_identical_and_tent_differs(scene, legacy_render):
    img, depth = scene
    base_out, base_lin, base_msgs, base_stats = legacy_render
    out, lin, msgs, stats = _render(_tensor(), img, depth, back_blend="legacy")
    assert out.tobytes() == base_out.tobytes() and lin.tobytes() == base_lin.tobytes()
    assert msgs == base_msgs
    assert stats["knee_ratio"] == cv.D_KNEE_LAYERED and "knee_diopters" not in stats
    assert any(m.startswith("  α-blend: D_KNEE_LAYERED=0.1, alpha_mean=") for m in msgs)
    tout, tlin, tmsgs, tstats = _render(_tensor(), img, depth, back_blend="tent")
    assert np.isfinite(tlin).all() and tlin.tobytes() != base_lin.tobytes()
    # exact tent stdout line, knee stats
    line = [m for m in tmsgs if m.startswith("  α-blend:")]
    assert len(line) == 1
    assert line[0] == (f"  α-blend: tent knee 0.1 D, alpha_mean={tstats['alpha_mean']:.3f} "
                       f"(layered identity snap)")
    assert tstats["knee_ratio"] is None
    assert tstats["knee_diopters"] == pytest.approx(0.1, abs=1e-12)
    # energy is kept (the snap and the tents both preserve it; borders aside)
    assert abs(tlin.sum() / base_lin.sum() - 1.0) < 0.02


@pytest.mark.slow
def test_render_knee_follows_the_tensor_without_back_diopters(scene):
    img, depth = scene
    *_, stats = _render(_tensor(v3=False), img, depth, back_blend="tent")
    assert stats["knee_ratio"] is None and stats["knee_diopters"] == 0.10


def test_render_tent_v1_no_front_is_finite(scene):
    img, depth = scene
    t = _tensor(od=V2_OD, v3=False)
    t.pop("front")
    t["schema_version"] = "1.0"
    depth = np.maximum(depth, np.float32(FOCUS))
    out, lin = cv.render(img, t, depth_m=depth, back_blend="tent")
    assert np.isfinite(lin).all()


def test_render_folded_path_follows_the_closed_form(scene):
    """front_focus=False: the back weights read the folded depth directly."""
    img, depth = scene
    out, lin = cv.render(img, _tensor(), depth_m=depth, front_focus=False, back_blend="tent")
    assert np.isfinite(lin).all()
    folded = (1.0 / (1.0 / FOCUS + np.abs(1.0 / depth.astype(np.float64) - 1.0 / FOCUS))
              ).astype(np.float32)
    w = _wt(folded, V3_OD)
    np.testing.assert_allclose(w, closed_back(folded, V3_OD), atol=1e-6)
    assert (np.count_nonzero(w > 1e-6, axis=0) <= 2).all()


def test_render_metre_depth_weights_follow_the_closed_form():
    """Linear-mapping style metre depth reaches the same diopter closed form."""
    z = np.linspace(0.7, 20.0, 500, dtype=np.float32).reshape(1, -1)
    np.testing.assert_allclose(_wt(z, V3_OD)[:, 0, :], closed_back(z, V3_OD)[:, 0, :], atol=1e-6)


def test_tent_midpoint_argmax_picks_the_node_nearer_focus():
    n = 1.0 / V3_OD[0] - 1.0 / V3_OD
    z = _z_from_x((n[1:] + n[:-1]) / 2).reshape(1, -1)
    w = _wt(z, V3_OD)
    am = np.argmax(w, axis=0)[0]
    assert (am == np.arange(len(V3_OD) - 1)).all()         # first maximum: the nearer node


def test_occlusion_on_branch_receives_the_tent_weights(monkeypatch):
    """The ON branch must hand _layered_composite the tent slab weights (not the legacy ones)."""
    import summicron.render._layered_composite as lc

    class _Captured(Exception):
        pass

    got = {}

    def spy(*a, **kw):
        got["slab_w"] = np.array(kw["slab_w"], copy=True)
        raise _Captured

    monkeypatch.setattr(lc, "_layered_composite", spy)
    img, _ = _scene(24, 16)
    t = _tensor(w=24)
    od = t["object_distances_m"]
    # per-column back diopter offsets: 0.15 D midpoint (node 1 vs node 2 tie), then others
    n = 1.0 / od[0] - 1.0 / od
    xs = np.array([(n[1] + n[2]) / 2 - 1e-4, 0.05, 0.25, 0.7, 1.1] + [0.35] * 19)
    depth = np.tile(_z_from_x(xs).astype(np.float32)[None, :], (16, 1))
    with pytest.raises(_Captured):
        cv.render(img, t, depth_m=depth, occlusion_compositing="on", back_blend="tent")
    expect = cv.compute_slab_weights_tent(depth, od)
    assert np.array_equal(got["slab_w"], expect)
    assert not np.array_equal(got["slab_w"], cv.compute_slab_weights(depth, od))
    # at the 0.15 D midpoint (nudged 1e-4 D toward focus: float32 depth cannot hold the exact tie)
    # the weight goes to node 1, the node nearer focus; the two weights are ~0.5 each
    assert int(np.argmax(got["slab_w"][:, 0, 0])) == 1
    assert abs(float(got["slab_w"][1, 0, 0]) - 0.5) < 1e-3


@pytest.mark.slow
def test_render_occlusion_on_under_tent(scene):
    img, depth = scene
    t = _tensor()
    out_l, lin_l = cv.render(img, t, depth_m=depth, front_focus=True,
                             front_mask=depth < np.float32(FOCUS),
                             occlusion_compositing="on")
    out_t, lin_t = cv.render(img, t, depth_m=depth, front_focus=True,
                             front_mask=depth < np.float32(FOCUS),
                             occlusion_compositing="on", back_blend="tent")
    assert np.isfinite(lin_t).all()
    assert abs(lin_t.sum() / lin_l.sum() - 1.0) < 0.03
    assert lin_t.tobytes() != lin_l.tobytes()


# ---------------------------------------------------------------------------
# the pipeline passes the keyword only when not legacy
# ---------------------------------------------------------------------------

class _Stop(Exception):
    pass


@pytest.fixture(scope="module")
def v2_npz(tmp_path_factory):
    from tests.fixtures.synthetic_tensor_v2 import write_synthetic_tensor_v2

    return write_synthetic_tensor_v2(tmp_path_factory.mktemp("s37tent") / "v2.npz")


@pytest.mark.parametrize("blend,expect_kw", [("legacy", False), ("tent", True)])
def test_pipeline_passes_back_blend_only_when_not_legacy(tmp_path, monkeypatch, v2_npz,
                                                         blend, expect_kw):
    from PIL import Image

    from summicron.depth import estimate as est

    n = 48
    Image.fromarray(np.full((n, n, 3), 40, np.uint8), "RGB").save(tmp_path / "in.png")
    monkeypatch.setattr(est, "extract_lidar_depth",
                        lambda p, target_hw=None, **kw: np.full((n, n), 2.0, np.float32))
    seen = {}

    def spy(*a, **kw):
        seen.update(kw)
        raise _Stop

    monkeypatch.setattr(cv, "render", spy)
    opts = RenderOptions(
        image_path=tmp_path / "in.png", tensor_path=v2_npz, focus_xy=(0.5, 0.5),
        depth_source="lidar", depth_guided="off", depth_mapping="diopter", depth_gain=1.0,
        hdr_source="none", tonemap="ci", back_blend=blend, save=False,
        out_dir=tmp_path / "out")
    with pytest.raises(_Stop):
        cv._run_render_pipeline(opts)
    assert ("back_blend" in seen) is expect_kw
    if expect_kw:
        assert seen["back_blend"] == "tent"


# ---------------------------------------------------------------------------
# load_tensor surfaces back_diopters only when stored
# ---------------------------------------------------------------------------

def test_load_tensor_back_diopters_only_for_v3(tmp_path, v2_npz):
    t2 = cv.load_tensor(v2_npz)
    assert set(t2["signed"]) == {
        "signed_diopters", "focus_index", "kernels_sha256", "kernels_front_sha256"}
    assert cv._tent_knees(t2, t2["object_distances_m"]) == (0.10, 0.10)
    from tests.fixtures.synthetic_tensor_v2 import (
        make_back_kernels, make_front_kernels, H_BACK, R_DEFAULT,
    )

    base = rk.assemble_tensor(
        make_back_kernels(),
        {"object_distances_m": V3_OD.copy(), "defocus_ratios": np.linspace(0, 1, D)})
    F = len(FRONT_DIOPTERS)
    d = rk.assemble_front_block(
        base, make_front_kernels(), np.asarray(FRONT_DIOPTERS, dtype=np.float64),
        front_transmission=np.full((R_DEFAULT, F), 0.98),
        front_transmission_nominal_disc=np.full((R_DEFAULT, F), 1.0),
        front_pixel_pitch_um=np.full((R_DEFAULT, F), 0.8),
        front_build=np.array("optiland 0.6.3 seed=24 rays_grid=1600 git=s37-b1"))
    d["back_diopters"] = BACK_DD.copy()
    p = tmp_path / "v3.npz"
    np.savez(str(p), **d)
    t3 = cv.load_tensor(p)
    assert t3["signed"]["back_diopters"].dtype == np.float64
    np.testing.assert_allclose(t3["signed"]["back_diopters"], BACK_DD, atol=0)
    assert set(t3["signed"]) == set(t2["signed"]) | {"back_diopters"}
    od_f = np.concatenate(([FOCUS], t3["front"]["object_distances_m"]))
    kb, kf = cv._tent_knees(t3, t3["object_distances_m"], od_f)
    assert kb == pytest.approx(0.1, abs=1e-9) and kf == pytest.approx(0.1, abs=1e-9)
    assert H_BACK == t3["kernels"].shape[-1]


# ---------------------------------------------------------------------------
# slow: the tiled engine under tent stays within the 0.5.2 tiled ceilings (DEP-12)
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_tiled_vs_reference_under_tent(scene):
    img, depth = scene
    t = _tensor()
    mask = depth < np.float32(FOCUS)
    _, ref = cv.render(img, t, depth_m=depth, front_focus=True, front_mask=mask,
                       back_blend="tent")
    _, til = cv.render(img, t, depth_m=depth, front_focus=True, front_mask=mask,
                       back_blend="tent", engine="tiled")
    res = tol.evaluate(np.asarray(ref), np.asarray(til), tier="B")
    assert res["ok"], tol.summary(res)

