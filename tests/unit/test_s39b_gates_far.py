"""s39b item 13: G-B-FAR derived from the shipped npz (U-4 under the s38 owner's C1-C5)."""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = ROOT / "scripts" / "build_psf"
if not (BUILD_DIR / "_gates.py").is_file():
    pytest.skip("scripts/build_psf absent (release tree)", allow_module_level=True)
sys.path.insert(0, str(BUILD_DIR))
import _gates as g  # noqa: E402

BACK_LIST = [0.1, 0.2]
FP = {"35": "f" * 64, "50": "e" * 64, "newlens": "d" * 64}
REG = {"35": "a.npz", "50": "b.npz", "newlens": "c.npz"}
D0 = g.D0_DELTA_SHA256


def sha32(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float32).tobytes()).hexdigest()


def run(key, far, shipped, reg=REG):
    return g.assemble_gb_gates(BACK_LIST, True, None, far, D0, FP[key], key, FP,
                               lens_artifacts=reg, shipped_far=shipped)


def test_c1_pass_literal_equals_shipped():
    out = run("35", g.FAR_NODE_SHA256["35"], {"35": g.FAR_NODE_SHA256["35"]})
    assert out["G-B-FAR"] is True


def test_c1_fail_literal_differs_from_shipped():
    with pytest.raises(SystemExit, match="G-B-FAR literal != shipped npz far node for lens 35"):
        run("35", g.FAR_NODE_SHA256["35"], {"35": "0" * 64})


def test_c1_rebuild_far_differs_is_a_fail_not_a_pass():
    out = run("35", "0" * 64, {"35": g.FAR_NODE_SHA256["35"]})
    assert out["G-B-FAR"] is False


def test_derived_far_for_key_without_literal(monkeypatch):
    far = "1" * 64
    assert "newlens" not in g.FAR_NODE_SHA256
    assert run("newlens", far, {"newlens": far})["G-B-FAR"] is True
    assert run("newlens", "2" * 64, {"newlens": far})["G-B-FAR"] is False


@pytest.mark.parametrize("shipped", [None, {}, {"newlens": None}, {"newlens": "xyz"}])
def test_c2_missing_or_bad_digest_hard_fails(shipped):
    with pytest.raises(SystemExit, match=r"G-B-FAR: shipped npz for lens newlens missing/unreadable/v1"):
        run("newlens", "1" * 64, shipped)


def _builder():
    import importlib.util
    spec = importlib.util.spec_from_file_location("brt_s39b", BUILD_DIR / "build_raytrace_tensor.py")
    m = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(m)
    except ImportError:
        pytest.skip("builder needs the optiland env")
    return m


def test_c2_builder_digests_missing_garbage_and_v1(tmp_path, monkeypatch):
    b = _builder()
    monkeypatch.setattr(b, "ROOT", tmp_path)
    d = tmp_path / "summicron" / "_artifacts"
    d.mkdir(parents=True)
    (d / "garbage.npz").write_bytes(b"not an npz")
    np.savez(d / "v1.npz", kernels=np.zeros((12, 11, 5, 5), np.float32))
    k = np.zeros((12, 11, 5, 5), np.float32)
    np.savez(d / "v2.npz", kernels=k, kernels_front=np.zeros((12, 12, 5, 5), np.float32))
    out = b.shipped_far_digests({"gone": "gone.npz", "bad": "garbage.npz", "v1": "v1.npz",
                                 "ok": "v2.npz"})
    assert out["gone"] is out["bad"] is out["v1"] is None
    assert out["ok"] == sha32(k[:, -1])
    for key in ("gone", "bad", "v1"):
        with pytest.raises(SystemExit, match="missing/unreadable/v1"):
            g.resolve_far_ref(key, out, {key: "x.npz"})


def test_c3_first_build_refused_for_registry_key():
    with pytest.raises(SystemExit, match="first-build refused"):
        g.check_lens_identity("newlens", "newlens", True, 2, True, {}, {}, {"newlens": "c.npz"})
    with pytest.raises(SystemExit, match="first-build refused"):
        g.assemble_gb_gates(BACK_LIST, True, None, "a" * 64, D0, "b" * 64, "newlens", {},
                            first_build=True, kernels_pins={}, lens_artifacts=REG)


def test_registry_key_satisfies_far_pin_need_but_not_kernels_pins():
    g._need_pins("newlens", ["KERNELS_SHA256", "KERNELS_FRONT_SHA256", "LENS_ARTIFACTS"], 2, True)
    with pytest.raises(SystemExit, match="KERNELS_SHA256"):
        g._need_pins("newlens", ["LENS_ARTIFACTS"], 2, True)


def test_c5_wording():
    assert g.gb_far_wording("35", REG) == "G-B-FAR"
    assert g.gb_far_wording("50", REG) == "G-B-FAR"
    w = g.gb_far_wording("newlens", REG)
    assert w == ("G-B-FAR (self-consistency: the rebuild reproduces the shipped far node; "
                 "not an independent pin)")
    assert g.gb_far_wording("unlisted", REG) == "G-B-FAR"


def test_real_shipped_npz_far_equals_literal():
    for key, fname in {"35": "psf_lens35_us3006249_fu0.4.npz",
                       "50": "psf_lens50_doublegauss_fu0.4.npz"}.items():
        path = ROOT / "summicron" / "_artifacts" / fname
        if not path.is_file():
            pytest.skip("shipped npz absent")
        with np.load(path, allow_pickle=False) as z:
            assert sha32(z["kernels"][:, -1]) == g.FAR_NODE_SHA256[key]
