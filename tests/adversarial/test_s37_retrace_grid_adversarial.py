"""s37 Tier A adversarial (grid lens): break the v3 back grid and its consumers.

The v3 back grid (R1, RULINGS 2026-12-05) is 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8,
1.0, 1.2 D and the 20 m cap (1.3786 D) behind the 0.7 m focus, plus the S2
focus delta at d0. Every test here is self-contained: synthetic tensors built
in-test (``tests/fixtures/synthetic_tensor_v2``), the committed
``tensors-v3-manifest.json`` (a tracked doc), nothing under ``runs/`` and no
other checkout.

Wrong-polarity probes (a flipped dD sign, swapped front/back halves, an
off-by-one focus_index, a back list in metres, a geometric list sneaking back)
each have an assertion that rejects them; where the production code cannot be
mutated from a test, the mutant is built in-test and the same assertion is
shown to reject it.

Every planted kernel fault recomputes ``kernels_sha256`` so the rejection (or
the acceptance) is caused by the rule under test, never by the sha check that
``validate_v2`` runs last.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from summicron.depth import diopter as dio
from summicron.depth import estimate as est
from summicron.psf_model import ray_kernel as rk
from summicron.render.convolve import (
    TensorValidationError,
    compute_slab_weights,
    load_tensor,
)
from tests.fixtures.synthetic_tensor_v2 import (
    FRONT_DIOPTERS,
    R_DEFAULT,
    make_back_kernels,
    make_front_kernels,
    make_synthetic_v1_dict,
    make_synthetic_v2_dict,
)

ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "doc/plan/phase2/section37_back-retrace-054/tensors-v3-manifest.json"

FOCUS = 0.7
FAR = 20.0
CAP_D = 1.0 / FOCUS - 1.0 / FAR                     # 1.3785714285714286
R1 = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, CAP_D])
OD_R1 = np.concatenate([[FOCUS], 1.0 / (1.0 / FOCUS - R1)])
OD_R1[-1] = FAR                                     # cap is assigned, not computed (A1)
OD_GEOM = np.asarray(rk.OBJECT_DISTANCES_M, dtype=np.float64)   # the 0.5.3 grid
BD_GEOM = 1.0 / FOCUS - 1.0 / OD_GEOM[1:]           # 0.407 ... 1.379 D
RATIOS = np.linspace(0.0, 1.0, 11)
FD = np.asarray(FRONT_DIOPTERS, dtype=np.float64)
LABEL_ATOL = 2e-6                                    # z_t is float32 against a float64 grid
ANCHOR = 0.611                                       # IMG_8286 (internal) anchor, numbers only


# --------------------------------------------------------------------------- builders
def _v3_dict(od=OD_R1, back_diopters=R1, front_labels=None):
    """A schema-2.0 tensor on the given back grid, built through the real assemblers."""
    od = np.asarray(od, dtype=np.float64).copy()
    base = rk.assemble_tensor(
        make_back_kernels(),
        {"object_distances_m": od, "defocus_ratios": RATIOS.copy()},
    )
    F = len(FD)
    out = rk.assemble_front_block(
        base,
        make_front_kernels(),
        FD.copy(),
        front_defocus_ratios=front_labels,
        front_transmission=np.full((R_DEFAULT, F), 0.98),
        front_transmission_nominal_disc=np.full((R_DEFAULT, F), 1.0),
        front_pixel_pitch_um=np.full((R_DEFAULT, F), 0.8),
        front_build=np.array("optiland 0.6.3 seed=24 rays_grid=1600 git=s37-adv-grid"),
    )
    if back_diopters is not None:
        out["back_diopters"] = np.asarray(back_diopters, dtype=np.float64).copy()
    return out


@pytest.fixture(scope="module")
def v3():
    return _v3_dict()


def _shallow(d, **repl):
    out = dict(d)
    out.update(repl)
    return out


def _with_kernels(d, k):
    """Replace the back block AND recompute its sha (isolates the rule under test)."""
    k = np.ascontiguousarray(k, dtype=np.float32)
    return _shallow(d, kernels=k, kernels_sha256=np.array(rk.array_sha256(k)))


def _save_load(d, tmp_path, name="t.npz"):
    p = tmp_path / name
    np.savez(str(p), **d)
    return load_tensor(str(p))


def _gates_module():
    spec = importlib.util.spec_from_file_location(
        "s37_adv_grid_gates", ROOT / "scripts" / "build_psf" / "_gates.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _l1(a):
    a = np.asarray(a, dtype=np.float64)
    return (a / a.sum()).astype(np.float32)


# --------------------------------------------------------------------------- the grid itself
def test_r1_grid_numbers():
    """The R1 object distances (spec 2.1) and the exact 20 m cap."""
    exp = [0.7, 0.75269, 0.81395, 0.88608, 0.97222, 1.07692, 1.20690, 1.59091,
           2.33333, 4.375, 20.0]
    assert np.allclose(OD_R1, exp, rtol=0, atol=6e-6)
    assert OD_R1[-1] == 20.0
    assert 1.0 / (1.0 / FOCUS - CAP_D) != 20.0      # why the cap must be assigned


@pytest.mark.skipif(not MANIFEST.is_file(), reason="doc/plan manifest absent (release tree)")
@pytest.mark.parametrize("lens", ["35", "50"])
def test_committed_manifest_back_grid_is_r1_not_geometric(lens):
    """A geometric (0.5.3) list sneaking back into the committed manifest fails here."""
    m = json.loads(MANIFEST.read_text())
    e = m["lenses"][lens]
    bd = np.asarray(e["back_diopters"], dtype=np.float64)
    od = np.asarray(e["object_distances_m"], dtype=np.float64)
    assert bd.shape == (10,) and od.shape == (11,)
    assert np.allclose(bd, R1, rtol=0, atol=1e-12)
    assert np.allclose(od, OD_R1, rtol=1e-12, atol=0)
    assert od[-1] == 20.0
    assert not np.allclose(od, OD_GEOM, rtol=1e-3)
    assert not np.allclose(bd, BD_GEOM, atol=1e-3)
    # the list is diopters, not metres: every node behind the focus is < 1/focus D
    assert np.all((bd > 0) & (bd < 1.0 / FOCUS))
    assert np.allclose(np.asarray(e["defocus_ratios"]), RATIOS, atol=1e-12)
    sd = np.asarray(e["signed_diopters"], dtype=np.float64)
    assert sd.shape == (23,) and int(e["focus_index"]) == 10
    assert np.allclose(sd[:10], -bd[::-1], atol=1e-12)
    assert sd[10] == 0.0
    assert np.allclose(sd[11:], FD, atol=1e-12)
    # Q2c labels in the manifest follow the R1 grid, not the geometric one
    lab = np.asarray(e["front_defocus_ratios"], dtype=np.float64)
    assert np.allclose(lab, rk.front_labels_from_back_curve(OD_R1, RATIOS, FOCUS, FD), atol=1e-9)
    assert not np.allclose(lab, rk.front_labels_from_back_curve(OD_GEOM, RATIOS, FOCUS, FD),
                           atol=1e-3)


# --------------------------------------------------------------------------- builder parser polarity
def test_parser_r1_maps_to_r1_grid_and_refuses_metres_and_sign_flip():
    g = _gates_module()
    lst = g.parse_back_diopters("0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,cap", FOCUS, FAR)
    od = g.back_axes_from_diopters(lst, FOCUS, FAR)
    assert np.allclose(od, OD_R1, rtol=1e-12, atol=0) and od[-1] == 20.0
    # the same nodes given in METRES (object distances) instead of diopters
    metres = ",".join(f"{v:.6f}" for v in OD_R1[1:-1]) + ",cap"
    with pytest.raises(SystemExit, match="FAIL"):
        g.parse_back_diopters(metres, FOCUS, FAR)
    # flipped dD sign (front-side values given as back nodes)
    flipped = ",".join(f"{-v:.6f}" for v in R1[:-1][::-1]) + ",cap"
    with pytest.raises(SystemExit, match="FAIL"):
        g.parse_back_diopters(flipped, FOCUS, FAR)
    # descending (far-to-near) order
    desc = ",".join(f"{v:.6f}" for v in R1[:-1][::-1]) + ",cap"
    with pytest.raises(SystemExit, match="FAIL"):
        g.parse_back_diopters(desc, FOCUS, FAR)


# --------------------------------------------------------------------------- loader: accepts
def test_v3_loads_through_file_with_its_own_grid(v3, tmp_path):
    t = _save_load(v3, tmp_path)
    assert np.allclose(t["object_distances_m"], OD_R1, rtol=1e-12, atol=0)
    assert np.allclose(t["defocus_ratios"], RATIOS)
    assert t["D"] == 11 and t["schema_version"] == "2.0"
    assert np.allclose(t["signed"]["signed_diopters"][:10], -R1[::-1], atol=1e-12)
    assert t["signed"]["focus_index"] == 10
    assert np.allclose(t["front"]["labels"],
                       rk.front_labels_from_back_curve(OD_R1, RATIOS, FOCUS, FD), atol=1e-12)


def test_v1_and_v2_load_exactly_as_before(tmp_path):
    v1 = make_synthetic_v1_dict()
    v2 = make_synthetic_v2_dict()
    t1 = _save_load(v1, tmp_path, "v1.npz")
    t2 = _save_load(v2, tmp_path, "v2.npz")
    v1_keys = {"kernels", "radial_edges", "defocus_ratios", "corpus_ref_long_edge",
               "delta_guard_applied", "object_distances_m", "focus_distance_m", "R", "D"}
    assert set(t1) == v1_keys
    assert set(t2) == v1_keys | {"schema_version", "front", "signed"}
    for t, src in ((t1, v1), (t2, v2)):
        assert np.array_equal(t["kernels"], src["kernels"])
        assert np.array_equal(t["object_distances_m"], OD_GEOM)
        assert np.array_equal(t["defocus_ratios"], src["defocus_ratios"])
    assert "back_diopters" not in v2
    assert np.allclose(t2["signed"]["signed_diopters"][:10], -BD_GEOM[::-1], atol=1e-12)


def test_v2_geometric_file_with_consistent_back_diopters_is_accepted():
    """back_diopters is a consistency key, not an R1 pin: a geometric file that
    stores its own (geometric) list validates; the R1 pin lives in the manifest."""
    d = make_synthetic_v2_dict()
    d["back_diopters"] = BD_GEOM.copy()
    rk.validate_v2(d)


def test_v1_file_ignores_a_back_diopters_key(tmp_path):
    """Schema 1.0 never runs validate_v2: an (even bogus) back_diopters key is
    ignored and does not appear in the load result (today's v1 behaviour)."""
    d = make_synthetic_v1_dict()
    d["back_diopters"] = np.array([9.0, 1.0])
    t = _save_load(d, tmp_path)
    assert "back_diopters" not in t
    assert np.array_equal(t["object_distances_m"], OD_GEOM)


# --------------------------------------------------------------------------- loader: rejects
def _mut_od_non_monotone(d):
    od = d["object_distances_m"].copy()
    od[[3, 4]] = od[[4, 3]]
    return _shallow(d, object_distances_m=od)


def _mut_od_missing_node(d):
    return _shallow(d, object_distances_m=np.delete(d["object_distances_m"], 5))


def _mut_kernels_missing_node(d):
    return _with_kernels(d, np.delete(d["kernels"], 5, axis=1))


def _mut_bd_missing_node(d):
    return _shallow(d, back_diopters=np.delete(d["back_diopters"], 5))


def _mut_bd_in_metres(d):
    return _shallow(d, back_diopters=d["object_distances_m"][1:].copy())


def _mut_bd_flipped_sign(d):
    return _shallow(d, back_diopters=-d["back_diopters"][::-1].copy())


def _mut_bd_geometric(d):
    return _shallow(d, back_diopters=BD_GEOM.copy())


def _mut_bd_with_focus(d):
    return _shallow(d, back_diopters=np.concatenate([[0.0], d["back_diopters"]]))


def _mut_od_geometric_sneaks_back(d):
    """od reverts to the 0.5.3 grid while every derived key keeps the R1 grid."""
    return _shallow(d, object_distances_m=OD_GEOM.copy())


def _mut_od_and_bd_geometric(d):
    """od and back_diopters both geometric; signed_diopters / labels still R1."""
    return _shallow(d, object_distances_m=OD_GEOM.copy(), back_diopters=BD_GEOM.copy())


def _mut_od_metres_scaled(d):
    """A unit slip: the R1 back nodes stored in cm-like scale (od x 100)."""
    od = d["object_distances_m"] * 100.0
    return _shallow(d, object_distances_m=od)


def _mut_labels_from_geometric(d):
    lab = rk.front_labels_from_back_curve(OD_GEOM, RATIOS, FOCUS, FD)
    return _shallow(d, front_defocus_ratios=lab)


def _mut_signed_flipped(d):
    return _shallow(d, signed_diopters=-d["signed_diopters"][::-1].copy())


def _mut_signed_halves_swapped(d):
    sd = d["signed_diopters"]
    return _shallow(d, signed_diopters=np.concatenate([sd[11:], [0.0], sd[:10]]))


def _mut_signed_head_geometric(d):
    sd = d["signed_diopters"].copy()
    sd[:10] = -BD_GEOM[::-1]
    return _shallow(d, signed_diopters=sd)


def _mut_signed_head_off_by_one(d):
    """The head shifted by one node (the cap dropped, the 0.1 D node duplicated as 0.05)."""
    sd = d["signed_diopters"].copy()
    sd[:10] = np.concatenate([sd[1:10], [-0.05]])
    return _shallow(d, signed_diopters=sd)


def _mut_focus_index(v):
    return lambda d: _shallow(d, focus_index=np.int64(v))


def _mut_d0_not_delta(d):
    k = d["kernels"].copy()
    k[5, 0] = k[5, 3]
    return _with_kernels(d, k)


def _mut_d0_delta_off_centre(d):
    k = d["kernels"].copy()
    c = k.shape[-1] // 2
    k[:, 0] = 0.0
    k[:, 0, c, c + 1] = 1.0
    return _with_kernels(d, k)


def _mut_back_adjacent_copy(d):
    k = d["kernels"].copy()
    k[2, 6] = k[2, 5]
    return _with_kernels(d, k)


def _mut_wrong_sha(d):
    s = str(d["kernels_sha256"])
    bad = ("0" if s[0] != "0" else "1") + s[1:]
    return _shallow(d, kernels_sha256=np.array(bad))


def _mut_stale_sha_from_geometric_file(d):
    return _shallow(d, kernels_sha256=np.array(rk.array_sha256(
        np.flip(d["kernels"], axis=1).copy())))


REJECTS = [
    ("od_non_monotone", _mut_od_non_monotone, "monotonically increasing"),
    ("od_missing_node", _mut_od_missing_node, "object_distances_m length"),
    ("kernels_missing_node", _mut_kernels_missing_node, "D = 11"),
    ("bd_missing_node", _mut_bd_missing_node, "back_diopters length"),
    ("bd_in_metres", _mut_bd_in_metres, "back_diopters"),
    ("bd_flipped_sign", _mut_bd_flipped_sign, "back_diopters"),
    ("bd_geometric", _mut_bd_geometric, "back_diopters inconsistent"),
    ("bd_with_focus_zero", _mut_bd_with_focus, "back_diopters length"),
    ("od_geometric_sneaks_back", _mut_od_geometric_sneaks_back, "back_diopters inconsistent"),
    ("od_and_bd_geometric", _mut_od_and_bd_geometric, "front_defocus_ratios|signed_diopters"),
    ("od_scaled_x100", _mut_od_metres_scaled, "object_distances_m\\[0\\]|back_diopters"),
    ("labels_from_geometric", _mut_labels_from_geometric, "front_defocus_ratios"),
    ("signed_flipped", _mut_signed_flipped, "signed_diopters"),
    ("signed_halves_swapped", _mut_signed_halves_swapped, "signed_diopters"),
    ("signed_head_geometric", _mut_signed_head_geometric, "signed_diopters inconsistent"),
    ("signed_head_off_by_one", _mut_signed_head_off_by_one, "signed_diopters"),
    ("focus_index_9", _mut_focus_index(9), "focus_index must be 10"),
    ("focus_index_11", _mut_focus_index(11), "focus_index must be 10"),
    ("d0_not_delta", _mut_d0_not_delta, "exact centred delta"),
    ("d0_delta_off_centre", _mut_d0_delta_off_centre, "exact centred delta"),
    ("back_adjacent_copy", _mut_back_adjacent_copy, "byte-equal"),
    ("wrong_kernels_sha", _mut_wrong_sha, "kernels_sha256 does not match"),
    ("stale_kernels_sha", _mut_stale_sha_from_geometric_file, "kernels_sha256 does not match"),
]


@pytest.mark.parametrize("name,mut,match", REJECTS, ids=[r[0] for r in REJECTS])
def test_v3_fault_is_rejected_by_validate(v3, name, mut, match):
    with pytest.raises(ValueError, match=match):
        rk.validate_v2(mut(v3))


@pytest.mark.parametrize(
    "name,mut,match",
    [r for r in REJECTS if r[0] in (
        "bd_in_metres", "od_geometric_sneaks_back", "signed_halves_swapped",
        "focus_index_11", "d0_not_delta", "back_adjacent_copy", "wrong_kernels_sha")],
    ids=["bd_in_metres", "od_geometric_sneaks_back", "signed_halves_swapped",
         "focus_index_11", "d0_not_delta", "back_adjacent_copy", "wrong_kernels_sha"])
def test_v3_fault_is_rejected_by_load_tensor(v3, tmp_path, name, mut, match):
    with pytest.raises(TensorValidationError, match=match):
        _save_load(mut(v3), tmp_path)


# --------------------------------------------------------------------------- re-used / interpolated back nodes
# Contract (task, Tier A adversarial grid lens): "a v3-grid file with ... a re-used
# or interpolated back node (a copy of a neighbour) ... is rejected". Hard rule:
# "a kernel made by mirroring, flipping or re-using another node" is forbidden.
# Only the adjacent, same-radial-bin, byte-equal case is checked by validate_v2.
def _mut_back_non_adjacent_copy(d):
    k = d["kernels"].copy()
    k[4, 5] = k[4, 2]
    return _with_kernels(d, k)


def _mut_back_cross_bin_copy(d):
    k = d["kernels"].copy()
    k[3, 4] = k[7, 4]
    return _with_kernels(d, k)


def _mut_back_flipped_neighbour(d):
    k = d["kernels"].copy()
    k[2, 6] = np.ascontiguousarray(np.fliplr(k[2, 5]))
    return _with_kernels(d, k)


def _mut_back_interpolated(d):
    k = d["kernels"].copy()
    k[6, 5] = _l1(0.5 * (k[6, 4].astype(np.float64) + k[6, 6].astype(np.float64)))
    return _with_kernels(d, k)


_BUG_INTERP = ("BUG (open item, no threshold ruled): validate_v2 does not reject a back node "
               "interpolated from its neighbours (L1-renormalised midpoint of d4 and d6); "
               "detecting it needs a residual threshold, measured real neighbour residuals "
               "0.11 to 0.72, for the user to rule")


@pytest.mark.parametrize("mut", [
    pytest.param(_mut_back_non_adjacent_copy, id="non_adjacent_copy"),
    pytest.param(_mut_back_cross_bin_copy, id="cross_radial_bin_copy"),
    pytest.param(_mut_back_flipped_neighbour, id="flipped_neighbour"),
    pytest.param(_mut_back_interpolated, id="interpolated_midpoint",
                 marks=pytest.mark.xfail(strict=True, reason=_BUG_INTERP)),
])
def test_v3_reused_or_interpolated_back_node_is_rejected(v3, mut):
    with pytest.raises(ValueError):
        rk.validate_v2(mut(v3))


def test_v2_file_without_back_diopters_keeps_validating_with_equal_neighbours(v3):
    """s37 A3 scope: the re-use guard applies only to files that store back_diopters; a
    0.5.3.1 style v2 --tensor file with a byte-equal neighbour validates as it did before."""
    k = v3["kernels"].copy()
    k[4, 6] = k[4, 5]
    k[2, 8] = k[5, 3]
    d = _with_kernels(v3, k)
    d.pop("back_diopters")
    rk.validate_v2(d)                                   # no ValueError: accepted as today
    with pytest.raises(ValueError):                     # the same bytes WITH the key are refused
        rk.validate_v2(_with_kernels(v3, k))


def test_front_node_made_from_same_dd_back_node_is_rejected(v3):
    """On the v3 grid the back d1 and the front +0.1 D share |dD|: a front node
    that is the flipped, centre-padded back d1 must fail E10."""
    kf = v3["kernels_front"].copy()
    Hb = v3["kernels"].shape[-1]
    Hf = kf.shape[-1]
    o = (Hf - Hb) // 2
    for r in range(R_DEFAULT):
        pad = np.zeros((Hf, Hf), dtype=np.float32)
        pad[o:o + Hb, o:o + Hb] = np.flipud(v3["kernels"][r, 1])
        kf[r, 0] = pad
    d = _shallow(v3, kernels_front=kf, kernels_front_sha256=np.array(rk.array_sha256(kf)))
    with pytest.raises(ValueError, match="E10"):
        rk.validate_v2(d)


# --------------------------------------------------------------------------- signed_view polarity
def _second_moment(k):
    k = np.asarray(k, dtype=np.float64)
    n = k.shape[-1]
    y, x = np.mgrid[:n, :n].astype(np.float64)
    w = k / k.sum()
    cy, cx = float((w * y).sum()), float((w * x).sum())
    return float((w * ((x - cx) ** 2 + (y - cy) ** 2)).sum())   # spread about the centroid


def _pairing_failures(view, t):
    """Every element of a signed view must be the kernel whose own grid gives
    its signed diopter: back i<10 -> kernels[:, d] with 1/od[d] - 1/focus == sd[i]
    (negative), i == 10 -> the delta, front i>10 -> the front node with fd == sd[i]."""
    sd = np.asarray(t["signed"]["signed_diopters"])
    fi = int(t["signed"]["focus_index"])
    od = np.asarray(t["object_distances_m"])
    k, kf = t["kernels"], t["front"]["kernels"]
    fd = np.asarray(t["front"]["signed_diopters"])
    bad = []
    if len(view) != len(sd):
        return ["length"]
    for i, v in enumerate(view):
        if i < fi:
            hits = [d for d in range(1, k.shape[1]) if np.array_equal(v, k[:, d])]
            if len(hits) != 1 or not np.isclose(1.0 / od[hits[0]] - 1.0 / FOCUS, sd[i],
                                                 atol=1e-9) or not sd[i] < 0:
                bad.append(i)
        elif i == fi:
            if not np.array_equal(v, k[:, 0]) or sd[i] != 0.0:
                bad.append(i)
        else:
            hits = [j for j in range(kf.shape[1]) if np.array_equal(v, kf[:, j])]
            if len(hits) != 1 or not np.isclose(fd[hits[0]], sd[i], atol=1e-9) or not sd[i] > 0:
                bad.append(i)
    return bad


def test_signed_view_pairs_each_kernel_with_its_own_v3_diopter(v3, tmp_path):
    t = _save_load(v3, tmp_path)
    sv = rk.signed_view(t)
    assert _pairing_failures(sv, t) == []
    # back blur grows away from focus (synthetic back widths grow with d); the
    # synthetic front blobs carry a diffuse tail, so only "not a delta" there
    m = [_second_moment(v[0]) for v in sv]
    assert m[10] == 0.0
    assert all(a > b for a, b in zip(m[:10], m[1:11]))          # far ... near back
    assert all(x > 0.0 for x in m[11:])
    # mutants of the signed index map are each caught by the same assertion
    k, kf, D = t["kernels"], t["front"]["kernels"], t["kernels"].shape[1]
    off_by_one = [k[:, min(D - 1, D - i)] if i < 10 else (k[:, 0] if i == 10 else kf[:, i - 11])
                  for i in range(len(sv))]
    swapped = [kf[:, 9 - i] if i < 10 else (k[:, 0] if i == 10 else k[:, min(D - 1, i - 10)])
               for i in range(len(sv))]
    back_reversed = [k[:, i + 1] if i < 10 else (k[:, 0] if i == 10 else kf[:, i - 11])
                     for i in range(len(sv))]
    for mutant in (off_by_one, swapped, back_reversed):
        assert _pairing_failures(mutant, t) != []


def test_signed_view_refuses_off_by_one_focus_index(v3, tmp_path):
    t = _save_load(v3, tmp_path)
    for fi in (9, 11):
        t2 = dict(t)
        t2["signed"] = dict(t["signed"], focus_index=fi)
        with pytest.raises(ValueError, match="focus_index"):
            rk.signed_view(t2)


# --------------------------------------------------------------------------- Q2c labels on the new grid
def _q2c_expected_r1(q):
    """Back curve on the R1 grid by hand: label = node index / 10 at R1 node
    |dD|s, linear in diopters between, extrapolated past the cap on the last
    interval (slope 0.1 / (cap - 1.2))."""
    x = np.concatenate([[0.0], R1])
    q = np.asarray(q, dtype=np.float64)
    out = np.interp(q, x, RATIOS)
    over = q > CAP_D
    out[over] = 1.0 + (q[over] - CAP_D) * (0.1 / (CAP_D - 1.2))
    return out


def test_q2c_front_labels_on_v3_grid_exact(v3):
    lab = rk.front_labels_from_back_curve(OD_R1, RATIOS, FOCUS, FD)
    exp = _q2c_expected_r1(FD)
    assert np.allclose(lab, exp, rtol=0, atol=1e-12)
    assert np.allclose(lab[:8], [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9], atol=1e-12)
    assert np.allclose(v3["front_defocus_ratios"], exp, atol=1e-12)
    # the 0.5.3 grid gives very different labels near focus (+0.1 D: 0.0246)
    geo = rk.front_labels_from_back_curve(OD_GEOM, RATIOS, FOCUS, FD)
    assert geo[0] == pytest.approx(0.1 / BD_GEOM[0] * 0.1, rel=1e-9)
    assert abs(geo[0] - lab[0]) > 0.07


def test_q2c_front_and_back_labels_symmetric_at_equal_dd():
    """|dD| 0.1 ... 0.4 D (HYB2 k <= 4): front label == back node label == 0.1 k."""
    for k in range(1, 5):
        q = 0.1 * k
        front = rk.front_labels_from_back_curve(OD_R1, RATIOS, FOCUS, np.array([q]))[0]
        back = float(np.interp(1.0 / (1.0 / FOCUS - q), OD_R1, RATIOS))
        assert front == pytest.approx(back, abs=1e-12)
        assert front == pytest.approx(0.1 * k, abs=1e-12)


# --------------------------------------------------------------------------- diopter mapping, both lenses
def _depth_at_dd(dd, anchor=ANCHOR):
    """Depth (m) whose signed diopter offset from the anchor is dd (positive = front)."""
    return 1.0 / (1.0 / anchor + dd)


@pytest.fixture(scope="module", params=["35", "50"])
def lens_od(request):
    if not MANIFEST.is_file():
        pytest.skip("doc/plan tensors-v3-manifest.json absent (release tree)")
    e = json.loads(MANIFEST.read_text())["lenses"][request.param]
    od = np.asarray(e["object_distances_m"], dtype=np.float64)
    assert np.allclose(od, OD_R1, rtol=1e-12)
    return od


def _signed(depth, od):
    return dio.signed_equivalent_depth(
        np.asarray(depth, dtype=np.float32), ANCHOR, gain=1.0, z_focus=float(od[0]),
        z_far=float(od[-1]), front_nodes_dp=FD)


def _folded(depth, od):
    return dio.diopter_equivalent_depth(
        np.asarray(depth, dtype=np.float32), ANCHOR, gain=1.0, z_focus=float(od[0]),
        z_far=float(od[-1]))


def test_diopter_at_anchor_and_a_hair_either_side(lens_od):
    od = lens_od
    d = np.array([[ANCHOR, ANCHOR * (1 + 1e-5), ANCHOR * (1 - 1e-5)]], dtype=np.float32)
    z, front, beyond, _ = _signed(d, od)
    lab = np.interp(z, od, RATIOS)
    # at the anchor: focus, label 0, not front (strict sign)
    assert z[0, 0] == np.float32(FOCUS) and lab[0, 0] == 0.0 and not front[0, 0]
    # a hair behind: back side, at or behind the focus, below node 1's label
    assert not front[0, 1] and z[0, 1] >= np.float32(FOCUS)
    assert 0.0 <= lab[0, 1] < 0.01
    # a hair in front: front side, nearer than the focus
    assert front[0, 2] and z[0, 2] < np.float32(FOCUS) and not beyond[0, 2]
    # folded mapping keeps the hair in front on the BACK side (|dD| magnitude)
    zf = _folded(d, od)
    assert np.all(zf >= np.float32(FOCUS))


@pytest.mark.parametrize("mode", ["signed", "folded"])
def test_diopter_each_back_node_lands_on_its_label(lens_od, mode):
    od = lens_od
    depth = np.array([[_depth_at_dd(-dd) for dd in R1[:-1]]], dtype=np.float32)
    if mode == "signed":
        z, front, _, _ = _signed(depth, od)
        assert not front.any()
    else:
        z = _folded(depth, od)
    assert np.all(z > np.float32(FOCUS))
    assert np.allclose(z[0], od[1:10], rtol=2e-6, atol=0)
    lab = np.interp(z, od, RATIOS)[0]
    assert np.allclose(lab, RATIOS[1:10], atol=LABEL_ATOL)


def test_diopter_front_nodes_signed_and_folded(lens_od):
    od = lens_od
    depth = np.array([[_depth_at_dd(+q) for q in FD]], dtype=np.float32)
    z, front, beyond, _ = _signed(depth, od)
    assert front.all() and not beyond.any()
    assert np.all(z < np.float32(FOCUS))
    assert np.allclose(z[0], 1.0 / (1.0 / FOCUS + FD), rtol=2e-6, atol=0)
    # folded (front_focus off): the same |dD| lands on the BACK curve; at the
    # four shared |dD| (0.1 ... 0.4 D) that is exactly the v3 node
    zf = _folded(depth, od)
    assert np.all(zf >= np.float32(FOCUS))
    assert np.allclose(np.interp(zf[0, :4], od, RATIOS), [0.1, 0.2, 0.3, 0.4], atol=LABEL_ATOL)


def test_diopter_between_nodes_and_monotone_sweep(lens_od):
    od = lens_od
    mids = 0.5 * (np.concatenate([[0.0], R1[:-1]]) + R1)
    depth = np.array([[_depth_at_dd(-m) for m in mids]], dtype=np.float32)
    z, front, _, _ = _signed(depth, od)
    lab = np.interp(z, od, RATIOS)[0]
    assert not front.any()
    for k in range(10):
        assert RATIOS[k] < lab[k] < RATIOS[k + 1], (k, lab[k])
    sweep = np.linspace(0.0, 1.0 / ANCHOR - 1e-3, 3001)        # every finite depth behind
    depth = np.array([[_depth_at_dd(-s) for s in sweep]], dtype=np.float32)
    lab = np.interp(_signed(depth, od)[0], od, RATIOS)[0]
    assert np.all(np.diff(lab) >= -1e-7)
    assert lab[0] == 0.0


def test_diopter_past_the_cap_is_exactly_the_last_node(lens_od):
    od = lens_od
    dds = [CAP_D + 1e-4, 1.5, 1.0 / ANCHOR - 1e-6]           # the last one ~ infinitely far
    depth = np.array([[_depth_at_dd(-x) for x in dds] + [1e6]], dtype=np.float32)
    for z in (_signed(depth, od)[0], _folded(depth, od)):
        assert np.all(z == np.float32(FAR))
        assert np.all(np.interp(z, od, RATIOS) == 1.0)


def test_diopter_front_past_two_dioptres_is_beyond(lens_od):
    depth = np.array([[_depth_at_dd(2.0 + 1e-3), _depth_at_dd(3.0), _depth_at_dd(2.0 - 1e-3)]],
                     dtype=np.float32)
    _, front, beyond, stats = _signed(depth, lens_od)
    assert front.all()
    assert beyond[0].tolist() == [True, True, False]
    assert stats["beyond_px"] == 2


def test_diopter_nonfinite_and_zero_depth(lens_od):
    od = lens_od
    depth = np.array([[np.nan, np.inf, -np.inf, 0.0, -1.0]], dtype=np.float32)
    z, front, beyond, _ = _signed(depth, od)
    zf = _folded(depth, od)
    # non-finite: the focus plane (documented; label 0), never front
    assert np.all(z[0, :3] == np.float32(FOCUS)) and np.all(zf[0, :3] == np.float32(FOCUS))
    assert not front[0, :3].any()
    # zero / negative depth: eps-clamped to 1 mm -> nearest possible object
    assert front[0, 3] and front[0, 4] and beyond[0, 3] and beyond[0, 4]
    assert np.all(zf[0, 3:] == np.float32(FAR))                 # folded: capped far side
    assert np.all(np.isfinite(z)) and np.all(np.isfinite(zf))


# --------------------------------------------------------------------------- linear metre mirror
def _linear(depth_row, anchor=1.5):
    row = np.asarray(depth_row, dtype=np.float32)
    full = np.full((4, max(row.size, 3)), anchor, dtype=np.float32)
    full[3, :row.size] = row
    # tap at the top-left corner: its 3x3 patch (rows 0-1) is all = anchor
    z, front, beyond, a = est.signed_tap_focus_shift(full, (0.0, 0.0), FOCUS, front_nodes_dp=FD)
    assert a == pytest.approx(anchor)
    return z[-1, :row.size], front[-1, :row.size], beyond[-1, :row.size]


def test_linear_back_pixels_land_on_v3_nodes_and_cap(lens_od):
    od = lens_od
    A = 1.5
    row = [A, A + 1e-4] + [A + (o - FOCUS) for o in od[1:]] + [A + 500.0]
    z, front, _ = _linear(row, A)
    assert not front.any()
    lab = np.interp(z, od, RATIOS)
    assert lab[0] == 0.0 and 0.0 <= lab[1] < 0.01
    assert np.allclose(lab[2:12], RATIOS[1:], atol=1e-5)
    assert lab[-1] == 1.0


def test_linear_front_mirror_magnitude_on_v3_grid(lens_od):
    """Metre mirror: a pixel x metres in front of the anchor takes |dD| =
    1/f - 1/(f + x) on the FRONT side. With x = od[k] - f that |dD| is the k-th
    R1 node, so its Q2c label equals the mirrored back pixel's label k/10."""
    od = lens_od
    A = 1.5
    xs = od[1:10] - FOCUS
    z, front, beyond = _linear([A - x for x in xs], A)
    assert front.all() and not beyond.any()
    assert np.all(z < np.float32(FOCUS))
    mag = 1.0 / z.astype(np.float64) - 1.0 / FOCUS
    assert np.allclose(mag, R1[:9], atol=2e-5)
    lab = rk.front_labels_from_back_curve(od, RATIOS, FOCUS, mag)
    assert np.allclose(lab, RATIOS[1:10], atol=2e-4)
    # a flipped sign (front pixel sent to the back side) would put z behind focus
    assert not np.any(z >= np.float32(FOCUS))


# --------------------------------------------------------------------------- slab weights on the v3 grid
def test_slab_weights_partition_on_v3_grid(lens_od):
    od = lens_od
    probes = np.concatenate([[FOCUS], od[1:], 0.5 * (od[:-1] + od[1:]), [25.0, 1e3]])
    depth = probes.astype(np.float32)[None, :]
    w = compute_slab_weights(depth, od)
    assert w.shape == (11, 1, probes.size)
    assert np.allclose(w.sum(axis=0), 1.0, atol=1e-6)
    assert w[0, 0, 0] == 1.0                                     # at focus: delta slab only
    assert np.all(w[-1, 0, -2:] == 1.0)                          # past the cap: last slab only
    # every probe's weight sits on slabs whose nodes bracket it (no grid mix-up)
    for j, p in enumerate(probes[:-2]):
        active = np.nonzero(w[:, 0, j] > 0)[0]
        assert od[max(active.min() - 1, 0)] <= p * (1 + 1e-6)
        assert p <= od[min(active.max() + 1, 10)] * (1 + 1e-6)
