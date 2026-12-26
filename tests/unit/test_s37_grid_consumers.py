"""Every consumer of the back object-distance grid reads the tensor's own grid.

Tests only. The v3 grid is the diopter list from the committed manifest; the v2
grid is ``ray_kernel.OBJECT_DISTANCES_M``. Synthetic kernels (small), no render.
"""
from __future__ import annotations

import ast
import inspect
import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
MAN = ROOT / "doc/plan/phase2/section37_back-retrace-054/tensors-v3-manifest.json"
sys.path.insert(0, str(ROOT / "tests" / "fixtures"))

from summicron.depth import diopter as dio  # noqa: E402
from summicron.depth import estimate as est  # noqa: E402
from summicron.psf_model import ray_kernel as rk  # noqa: E402

import synthetic_tensor_v2 as stv  # noqa: E402

FOCUS = 0.7
CAP_D = 1.0 / FOCUS - 1.0 / 20.0  # 1.378571...


@pytest.fixture(scope="module")
def v3_od():
    if not MAN.is_file():
        pytest.skip("doc/plan tensors-v3-manifest.json absent (release tree)")
    m = json.loads(MAN.read_text())
    od = np.asarray(m["lenses"]["35"]["object_distances_m"], dtype=np.float64)
    assert od.size == 11
    return od


@pytest.fixture(scope="module")
def v2_od():
    return np.asarray(rk.OBJECT_DISTANCES_M, dtype=np.float64)


@pytest.fixture(scope="module")
def ratios():
    return np.linspace(0.0, 1.0, 11)


def _v2_dict(od):
    base = stv.make_synthetic_v1_dict()
    base["object_distances_m"] = np.asarray(od, dtype=np.float64)
    kf = stv.make_front_kernels(front_diopters=stv.FRONT_DIOPTERS)
    F = len(stv.FRONT_DIOPTERS)
    R = 12
    return rk.assemble_front_block(
        base, kf, np.asarray(stv.FRONT_DIOPTERS, dtype=np.float64),
        front_transmission=np.full((R, F), 0.98),
        front_transmission_nominal_disc=np.full((R, F), 1.0),
        front_pixel_pitch_um=np.full((R, F), 0.8),
        front_build=np.array("synthetic s37 A4"),
    )


@pytest.fixture(scope="module")
def t_v3(v3_od):
    return _v2_dict(v3_od)


@pytest.fixture(scope="module")
def t_v2(v2_od):
    return _v2_dict(v2_od)


def test_interp_maps_nodes_to_labels(v3_od, v2_od, ratios):
    for od in (v3_od, v2_od):
        assert od[0] == 0.7 and od[-1] == 20.0
        got = np.interp(od, od, ratios)
        np.testing.assert_array_equal(got, ratios)
    # v3 nodes sit evenly in diopters: label k <-> 0.1*k D for k <= 6 (0.1..0.6 D)
    # (the list is 0.1 .. 0.6, 0.8, 1.0, 1.2, cap)
    dd = 1.0 / FOCUS - 1.0 / v3_od
    np.testing.assert_allclose(dd[:7], [0, .1, .2, .3, .4, .5, .6], atol=1e-12)
    # midway between two v3 nodes the label is the linear mean in metres
    mid = 0.5 * (v3_od[3] + v3_od[4])
    assert np.interp(mid, v3_od, ratios) == pytest.approx(0.35)
    # the v2 labels are unchanged: linspace on the geometric metre grid
    assert np.interp(v2_od[4], v2_od, ratios) == pytest.approx(0.4)


def test_grid_stored_labels_are_linspace(t_v3, t_v2):
    for t in (t_v3, t_v2):
        np.testing.assert_array_equal(t["defocus_ratios"], np.linspace(0, 1, 11))


@pytest.mark.parametrize("which", ["v3", "v2"])
def test_diopter_cap_is_1_3786(which, v3_od, v2_od, ratios):
    od = v3_od if which == "v3" else v2_od
    depth = np.array([[0.7, 5.0, 1e4, np.inf]], dtype=np.float32)
    z = dio.diopter_equivalent_depth(
        depth, 0.7, gain=50.0, z_focus=float(od[0]), z_far=float(od[-1])
    )
    assert float(z.min()) == pytest.approx(0.7, rel=1e-6)  # no offset -> focus
    # huge gain saturates at the far node: cap = 1/0.7 - 1/20 D
    assert float(z[0, 2]) == pytest.approx(20.0, rel=1e-5)
    assert float(od[0] ** -1 - od[-1] ** -1) == pytest.approx(CAP_D, abs=1e-12)
    assert round(CAP_D, 4) == 1.3786
    dm = np.interp(z.astype(np.float64), od, ratios)
    assert dm[0, 2] == pytest.approx(1.0)
    assert dm[0, 0] == pytest.approx(0.0, abs=1e-5)  # float32 z_t


def test_signed_tap_focus_shift_takes_no_grid_and_labels_are_per_grid(v3_od, v2_od, ratios):
    """signed_tap_focus_shift has no grid parameter (the metre mirror is grid-free); the
    depth -> label step np.interp(z, od, ratios) is where the grid enters, so the same z on the
    two grids must give the per-grid expected labels (a v3 node z_k is exactly k / 10)."""
    params = set(inspect.signature(est.signed_tap_focus_shift).parameters)
    assert not params & {"object_distances_m", "od", "tensor", "defocus_ratios"}
    z = np.asarray(v3_od[1:], dtype=np.float64)
    lab3 = np.interp(z, v3_od, ratios)
    lab2 = np.interp(z, v2_od, ratios)
    np.testing.assert_allclose(lab3, np.arange(1, 11) / 10.0, atol=1e-12)
    k = 0
    for zz, l2 in zip(z, lab2):
        k = int(np.searchsorted(v2_od, zz, side="right")) - 1
        k = min(k, 9)
        t = (zz - v2_od[k]) / (v2_od[k + 1] - v2_od[k])
        assert l2 == pytest.approx((k + t) / 10.0, abs=1e-12)
    # near-focus nodes sit at a label the 0.5.3 grid reaches only much further out
    assert lab3[0] > lab2[0] * 1.5


def test_linear_back_pixels_land_on_v3_nodes(v3_od, ratios):
    n = 21
    depth = np.full((n, n), 0.7, dtype=np.float32)
    depth[0, :11] = v3_od.astype(np.float32)  # tap (0.5, 0.5) = (10, 10) holds 0.7
    z, front, beyond, anchor = est.signed_tap_focus_shift(
        depth, (0.5, 0.5), 0.7, front_nodes_dp=np.asarray(stv.FRONT_DIOPTERS)
    )
    assert anchor == pytest.approx(0.7)
    assert not front.any() and not beyond.any()
    np.testing.assert_allclose(z[0, :11], v3_od, rtol=1e-6)
    dm = np.interp(z[0, :11].astype(np.float64), v3_od, ratios)
    np.testing.assert_allclose(dm, ratios, atol=1e-6)


def test_q2c_front_labels_follow_own_back_grid(t_v3, t_v2, v3_od, v2_od, ratios):
    for t, od in ((t_v3, v3_od), (t_v2, v2_od)):
        want = rk.front_labels_from_back_curve(od, ratios, FOCUS, stv.FRONT_DIOPTERS)
        np.testing.assert_array_equal(np.asarray(t["front_defocus_ratios"]), want)
        # the render's inline front-label block (convolve.py) is not callable; it is covered through
        # the render in test_s37_render_grid_v3.py::test_front_labels_follow_the_tensors_back_grid
    # on v3 the back nodes at 0.1..0.6 D give front labels k/10 at +0.1..+0.6 D
    f3 = np.asarray(t_v3["front_defocus_ratios"])
    np.testing.assert_allclose(f3[:4], [0.1, 0.2, 0.3, 0.4], atol=1e-12)
    # the grids differ, so the labels differ at +0.1 D (re-label, not a bug)
    assert abs(f3[0] - float(t_v2["front_defocus_ratios"][0])) > 1e-3
    # past the far back node (1.3786 D) the labels extrapolate linearly (the clamp lives elsewhere)
    assert f3[-1] > 1.0 and f3[-1] > f3[-2]


def test_signed_view_uses_own_back_block(t_v3, tmp_path):
    from summicron.render import convolve as cv

    path = tmp_path / "t_v3.npz"
    np.savez(str(path), **t_v3)
    t = cv.load_tensor(path)
    np.testing.assert_allclose(t["object_distances_m"], t_v3["object_distances_m"])
    view = rk.signed_view(t)
    fi = int(np.asarray(t_v3["focus_index"]))
    assert fi == rk.FOCUS_INDEX_V2
    assert fi == 10 and len(view) == 23
    np.testing.assert_array_equal(view[fi], t["kernels"][:, 0])
    np.testing.assert_array_equal(view[0], t["kernels"][:, 10])


def test_q3_clamp_note_unchanged():
    from summicron.render import convolve as cv

    nodes = np.asarray(stv.FRONT_DIOPTERS)
    z = np.array([[1.0 / (1 / 0.7 + 2.5), 1.0 / (1 / 0.7 + 0.5), 0.9]], dtype=np.float32)
    front = np.array([[True, True, False]])
    beyond = np.array([[True, False, False]])
    lines: list[str] = []
    cv._emit_front_lookup(lines.append, z_t=z, front=front, beyond=beyond,
                          focus_m=0.7, nodes=nodes)
    assert any("front-focus: signed (schema 2.0), front_px=2 (66.667%)" in s for s in lines)
    note = [s for s in lines if "note:" in s]
    assert note == [
        "  note: 1 front px (50.000% of front px) are nearer than the nearest "
        "front node (2.000 D) and are clamped to it"
    ]
    # the clamp threshold is the largest FRONT node and does not depend on the back grid
    z2, f2, b2, _ = est.signed_tap_focus_shift(
        np.full((5, 5), 0.2, dtype=np.float32), (0.5, 0.5), 0.7, front_nodes_dp=nodes)
    assert not f2.any()


def test_no_literal_geometric_back_list_in_depth_or_render():
    geo = {0.98, 1.37, 1.91, 2.68, 3.74, 5.23, 7.32, 10.23, 14.3}
    hits = []
    for sub in ("depth", "render"):
        for p in sorted((ROOT / "summicron" / sub).glob("*.py")):
            tree = ast.parse(p.read_text())
            for node in ast.walk(tree):
                if isinstance(node, (ast.List, ast.Tuple)):
                    vals = {round(float(e.value), 2) for e in node.elts
                            if isinstance(e, ast.Constant) and isinstance(e.value, (int, float))}
                    if len(vals & geo) >= 3:
                        hits.append(f"{p.name}:{node.lineno}")
    assert not hits, hits
    # grep-level check for the same list written as text in code
    for sub in ("depth", "render"):
        for p in (ROOT / "summicron" / sub).glob("*.py"):
            for i, ln in enumerate(p.read_text().splitlines(), 1):
                code = ln.split("#")[0]
                assert not ("1.91" in code and "2.68" in code), f"{p.name}:{i}"


def test_auto_gain_reads_od_minus3_and_is_off_render_path(v3_od, v2_od):
    depth = np.full((8, 8), 0.7, dtype=np.float32)
    depth[:2] = 3.0
    for od in (v3_od, v2_od):
        g = dio.auto_gain(depth, 0.7, z_focus=0.7, od=od)
        dp_target = 1 / 0.7 - 1 / od[-3]
        p98 = np.percentile(np.abs(1 / depth.astype(np.float64) - 1 / 0.7), 98)
        assert g == pytest.approx(float(np.clip(dp_target / p98, 1.0, 2.0)))
    # nothing in the package calls it: the render path uses gain 1.0 under diopter
    for p in (ROOT / "summicron").rglob("*.py"):
        if p.name == "diopter.py":
            continue
        assert "auto_gain(" not in p.read_text(), p
