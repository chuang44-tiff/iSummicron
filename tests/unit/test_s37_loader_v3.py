"""Loader and schema for the v3 back grid (``back_diopters``).

``validate_v2`` accepts the retraced back grid (the diopter list) and still accepts
v1/v2 files exactly as before. ``convolve.py`` is untouched.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from summicron.psf_model import ray_kernel as rk
from summicron.render.convolve import load_tensor
from tests.fixtures.synthetic_tensor_v2 import (
    FRONT_DIOPTERS,
    H_BACK,
    R_DEFAULT,
    make_back_kernels,
    make_front_kernels,
    make_synthetic_v1_dict,
    make_synthetic_v2_dict,
)

ROOT = Path(__file__).resolve().parents[2]
BACK_D = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.0 / 0.7 - 1.0 / 20.0])
OD_V3 = np.concatenate([[0.7], 1.0 / (1.0 / 0.7 - BACK_D)])
# NB: back nodes are BEHIND the focus (farther), so od = 1/(1/0.7 - dD).
D = 11


def _v3_dict():
    od = OD_V3.copy()
    base = rk.assemble_tensor(
        make_back_kernels(), {"object_distances_m": od, "defocus_ratios": np.linspace(0, 1, D)})
    F = len(FRONT_DIOPTERS)
    out = rk.assemble_front_block(
        base,
        make_front_kernels(),
        np.asarray(FRONT_DIOPTERS, dtype=np.float64),
        front_transmission=np.full((R_DEFAULT, F), 0.98),
        front_transmission_nominal_disc=np.full((R_DEFAULT, F), 1.0),
        front_pixel_pitch_um=np.full((R_DEFAULT, F), 0.8),
        front_build=np.array("optiland 0.6.3 seed=24 rays_grid=1600 git=s37-a3"),
    )
    out["back_diopters"] = BACK_D.copy()
    return out


@pytest.fixture(scope="module")
def v3():
    return _v3_dict()


def _copy(d):
    return {k: np.array(v, copy=True) for k, v in d.items()}


def test_od_grid_is_back_diopters():
    assert np.allclose(1.0 / 0.7 - 1.0 / OD_V3[1:], BACK_D, atol=1e-12)
    assert OD_V3[-1] == pytest.approx(20.0)


def test_synthetic_v3_validates(v3):
    rk.validate_v2(v3)


def test_synthetic_v3_loads_from_file(v3, tmp_path):
    p = tmp_path / "v3.npz"
    np.savez(str(p), **v3)
    t = load_tensor(str(p))
    assert np.allclose(t["object_distances_m"], OD_V3)
    assert t["D"] == 11
    assert "front" in t and "signed" in t


def test_v2_without_back_diopters_still_validates():
    v2 = make_synthetic_v2_dict()
    assert "back_diopters" not in v2
    rk.validate_v2(v2)


def test_v1_and_v2_load_unchanged(tmp_path):
    p1 = tmp_path / "v1.npz"
    p2 = tmp_path / "v2.npz"
    np.savez(str(p1), **make_synthetic_v1_dict())
    np.savez(str(p2), **make_synthetic_v2_dict())
    t1 = load_tensor(str(p1))
    t2 = load_tensor(str(p2))
    assert {"front", "signed"}.isdisjoint(t1)
    assert {"front", "signed"} <= set(t2)
    assert np.array_equal(t1["kernels"], t2["kernels"])
    assert np.array_equal(t1["object_distances_m"], rk.OBJECT_DISTANCES_M)
    assert str(rk.SCHEMA_VERSION_V2) == "2.0"


def test_signed_view_map(v3, tmp_path):
    p = tmp_path / "v3.npz"
    np.savez(str(p), **v3)
    t = load_tensor(str(p))
    sv = rk.signed_view(t)
    k, kf = t["kernels"], t["front"]["kernels"]
    assert len(sv) == 11 + len(FRONT_DIOPTERS)
    for i in range(10):
        assert np.array_equal(sv[i], k[:, 10 - i])
    assert np.array_equal(sv[10], k[:, 0])
    for i in range(11, len(sv)):
        assert np.array_equal(sv[i], kf[:, i - 11])


def test_signed_diopters_head_is_minus_back_reversed(v3):
    sd = v3["signed_diopters"]
    assert np.allclose(sd[:10], -BACK_D[::-1], atol=1e-9)
    assert sd[10] == 0.0
    assert np.allclose(sd[11:], FRONT_DIOPTERS)


def test_d0_is_exact_delta(v3):
    delta = rk.make_delta(H_BACK).astype(np.float32)
    for r in range(R_DEFAULT):
        assert np.array_equal(v3["kernels"][r, 0], delta)


def test_q2c_front_ratios_equal_recompute(v3):
    lab = rk.front_labels_from_back_curve(
        v3["object_distances_m"], v3["defocus_ratios"], 0.7, v3["front_signed_diopters"])
    assert np.allclose(v3["front_defocus_ratios"], lab, rtol=0, atol=1e-9)


def test_refuse_wrong_back_diopters(v3):
    d = _copy(v3)
    d["back_diopters"][4] += 0.01
    with pytest.raises(ValueError, match="back_diopters"):
        rk.validate_v2(d)


def test_refuse_back_diopters_leading_zero(v3):
    d = _copy(v3)
    d["back_diopters"] = np.concatenate([[0.0], BACK_D])
    with pytest.raises(ValueError, match="back_diopters"):
        rk.validate_v2(d)


def test_refuse_back_diopters_not_increasing(v3):
    d = _copy(v3)
    d["back_diopters"][[2, 3]] = d["back_diopters"][[3, 2]]
    with pytest.raises(ValueError, match="back_diopters"):
        rk.validate_v2(d)


def test_refuse_non_monotone_od(v3):
    d = _copy(v3)
    d["object_distances_m"][[3, 4]] = d["object_distances_m"][[4, 3]]
    with pytest.raises(ValueError, match="monotonically increasing"):
        rk.validate_v2(d)


def test_refuse_non_delta_d0(v3):
    d = _copy(v3)
    d["kernels"][5, 0] = d["kernels"][5, 3]
    with pytest.raises(ValueError, match="exact centred delta"):
        rk.validate_v2(d)


def test_refuse_back_node_equal_to_neighbour(v3):
    d = _copy(v3)
    d["kernels"][2, 6] = d["kernels"][2, 5]
    with pytest.raises(ValueError, match="byte-equal"):
        rk.validate_v2(d)


REAL = [
    ("v3clean", "psf_lens35_us3006249_fu0.4.npz"),
    ("v3clean", "psf_lens50_doublegauss_fu0.4.npz"),
    ("v3", "psf_lens35_us3006249_fu0.4.npz"),
    ("v3", "psf_lens50_doublegauss_fu0.4.npz"),
]


@pytest.mark.parametrize("sub,name", REAL)
def test_real_v3_files_validate(sub, name):
    p = ROOT / "runs" / "s37" / "tensors" / sub / name
    if not p.exists():
        pytest.skip(f"{p} absent")
    with np.load(str(p), allow_pickle=False) as z:
        rk.validate_v2(z)
        assert z["back_diopters"].shape == (10,)
        assert z["back_diopters"][0] > 0
    t = load_tensor(str(p))
    sv = rk.signed_view(t)
    assert len(sv) == 23
