"""s37 A1: builder hardening for ``--back-diopters`` (pure helpers in ``scripts/build_psf/_gates.py``).

Runs in env ``isummicron`` without optiland: ``_gates`` is numpy-only. The build script itself
needs optiland, so its wiring is checked by source inspection only (no trace is run).
"""
from __future__ import annotations

import ast
import hashlib
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = ROOT / "scripts" / "build_psf"
if not (BUILD_DIR / "_gates.py").is_file():
    pytest.skip("scripts/build_psf absent (release tree)", allow_module_level=True)
if str(BUILD_DIR) not in sys.path:
    sys.path.insert(0, str(BUILD_DIR))

import _gates as g  # noqa: E402

FOCUS, FAR = 0.7, 20.0
R1 = "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,cap"
R1_OD = [0.7, 0.7527, 0.8140, 0.8861, 0.9722, 1.0769, 1.2069, 1.5909, 2.3333, 4.375, 20.0]
V3_DIR = ROOT / "runs" / "s37" / "tensors" / "v3clean"
V2_DIR = ROOT / "runs" / "s37" / "tensors" / "v2"
SHIP_DIR = ROOT / "summicron" / "_artifacts"
LENS_FILES = {"35": "psf_lens35_us3006249_fu0.4.npz", "50": "psf_lens50_doublegauss_fu0.4.npz"}


def parse(text):
    return g.parse_back_diopters(text, FOCUS, FAR)


def sha(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float32).tobytes()).hexdigest()


# ------------------------------------------------------------------ purity
def test_gates_imports_numpy_only():
    tree = ast.parse((BUILD_DIR / "_gates.py").read_text())
    mods = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            mods.update(a.name.split(".")[0] for a in n.names)
        elif isinstance(n, ast.ImportFrom) and n.module and n.level == 0:
            mods.add(n.module.split(".")[0])
    assert mods <= {"__future__", "numpy", "math"}, mods


def test_build_script_wiring():
    src = (BUILD_DIR / "build_raytrace_tensor.py").read_text()
    assert "a.back_diopters is not None" in src
    assert "if a.back_diopters:" not in src
    assert "rk.OBJECT_DISTANCES_M[0]" in src or "_rk0.OBJECT_DISTANCES_M[0]" in src
    assert "1.0 / 0.7" not in src and "(0.7, 20.0)" not in src
    assert "def back_axes_from_diopters" not in src          # moved to _gates
    assert "gates_pass(gates)" in src
    assert "spec reference 249" not in src


# ------------------------------------------------------------------ parser
def test_r1_list_axes():
    back = parse(R1)
    assert back[-1] == "cap" and len(back) == 10
    od = g.back_axes_from_diopters(back, FOCUS, FAR)
    assert od.shape == (11,)
    assert od[-1] == 20.0 and od[0] == 0.7
    assert np.allclose(od, R1_OD, atol=5e-5)
    exact = [0.7] + [1.0 / (1.0 / 0.7 - d) for d in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2)] + [20.0]
    assert np.allclose(od, exact, rtol=1e-12, atol=0)


def test_cap_is_assigned_not_computed():
    # the computed value is 19.999999999999982; the cap token must map to exactly far_m
    assert 1.0 / (1.0 / 0.7 - (1.0 / 0.7 - 1.0 / 20.0)) != 20.0
    assert g.back_axes_from_diopters(parse(R1), 0.7, 20.0)[-1] == 20.0


def test_whitespace_tolerated():
    assert parse(" 0.1 , 0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2 , cap ") == parse(R1)


@pytest.mark.parametrize("text", [
    "", "   ", "\t",
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,",                      # trailing empty token
    "0.1,,0.3,0.4,0.5,0.6,0.8,1.0,1.2,cap",                      # empty token
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,cap",                       # 9
    "0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,1.0,1.2,cap",               # 11
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,nan",
    "nan,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,cap",
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,inf,cap",
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,-inf,cap",
    "0,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,cap",                     # zero
    "-0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,cap",                  # negative
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.4286,cap",                # == 1/focus
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.5,cap",                   # > 1/focus
    "0.1,0.2,0.3,0.3,0.5,0.6,0.8,1.0,1.2,cap",                   # repeated value
    "0.1,0.2,0.4,0.3,0.5,0.6,0.8,1.0,1.2,cap",                   # decreasing
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.3786,cap",                # not below cap (1.37857)
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,1.3",                   # no cap
    "cap,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,1.3",                   # cap first
    "0.1,0.2,0.3,0.4,cap,0.6,0.8,1.0,1.2,1.3",                   # cap in the middle
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,CAP",
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,Cap",
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,cap,cap",                   # repeated
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,cap,cap",
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,x",                     # not a float
])
def test_parser_refuses(text):
    with pytest.raises(SystemExit) as e:
        parse(text)
    assert "FAIL" in str(e.value.code)


def test_parser_refuses_none():
    with pytest.raises(SystemExit):
        g.parse_back_diopters(None, FOCUS, FAR)


def test_axes_refuses_bad_token_and_beyond_focus():
    with pytest.raises(SystemExit):
        g.back_axes_from_diopters([0.1, "capp"], 0.7, 20.0)
    with pytest.raises(SystemExit):
        g.back_axes_from_diopters([1.5], 0.7, 20.0)


def test_parser_uses_given_focus_and_far():
    # a 1.0 m focus: 1/focus = 1.0 D, so 1.2 D is refused and cap = 1 - 1/20
    with pytest.raises(SystemExit):
        g.parse_back_diopters(R1, 1.0, 20.0)
    ok = g.parse_back_diopters("0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,cap", 1.0, 20.0)
    assert g.back_axes_from_diopters(ok, 1.0, 20.0)[-1] == 20.0


# ------------------------------------------------------------------ G-B tri-state
def test_gb_status():
    r1 = [float(v) for v in R1.split(",")[:-1]] + [1.0 / 0.7 - 1.0 / 20.0]
    assert g.gb_status(None, True, None) is True
    assert g.gb_status(None, False, None) is False
    assert g.gb_status(None, True, r1) is True            # no custom list: the pin list is irrelevant
    assert g.gb_status(r1, True, None) == "N/A"           # never PASS, even with sha_ok
    assert g.gb_status(r1, False, None) == "N/A"
    assert g.gb_status(r1, True, [0.4] * 10) == "N/A"      # pin list differs
    assert g.gb_status(r1, True, r1[:-1]) == "N/A"
    assert g.gb_status(r1, True, list(r1)) is True         # matching pin list: real comparison
    assert g.gb_status(r1, False, list(r1)) is False
    assert g.gb_status(r1, True, [v * (1 + 1e-13) for v in r1]) is True


def test_gates_pass_excludes_na_and_never_passes_it():
    assert g.gates_pass({"G-B": "N/A", "G-S": True})
    assert not g.gates_pass({"G-B": "N/A", "G-S": False})
    assert not g.gates_pass({"G-B": False, "G-S": True})
    assert g.gates_pass({"G-B": True})
    assert g.gate_label("N/A") == "N/A" and g.gate_label(True) == "PASS" and g.gate_label(False) == "FAIL"


# ------------------------------------------------------------------ G-B-FAR / G-B-FRONT (synthetic)
def _synthetic(lens="35"):
    """A tiny stand-in with the right far/d0 bytes is impossible, so planted faults are checked
    against the digests: build digests and flip one input at a time."""
    rng = np.random.default_rng(0)
    k = rng.random((12, 3, 5, 5), dtype=np.float32)
    k[:, 0] = 0
    k[:, 0, 2, 2] = 1.0
    return k


def test_far_gate_planted_faults():
    k = _synthetic()
    # synthetic far node cannot equal the 0.5.3 sha -> a planted/altered far node fails
    assert not g.gb_far_ok(sha(k[:, -1]), sha(k[:, 0]), "35")
    far35, d0 = g.FAR_NODE_SHA256["35"], g.D0_DELTA_SHA256
    assert g.gb_far_ok(far35, d0, "35")
    assert not g.gb_far_ok(far35, d0, "50")                      # wrong lens
    assert not g.gb_far_ok("0" * 64, d0, "35")                   # altered far node
    assert not g.gb_far_ok(far35, sha(k[:, 1]), "35")            # non-delta d0
    k2 = k.copy()
    k2[:, 0, 2, 2] = 0.99
    assert sha(k2[:, 0]) != g.D0_DELTA_SHA256
    assert not g.gb_far_ok(far35, sha(k2[:, 0]), "35")


def test_front_gate_planted_fault():
    pins = {"35": "a" * 64, "50": "b" * 64}
    assert g.gb_front_ok("a" * 64, "35", pins)
    assert not g.gb_front_ok("b" * 64, "35", pins)
    assert not g.gb_front_ok("a" * 63 + "c", "35", pins)


# ------------------------------------------------------------------ reuse-cache context
def test_cache_context():
    od = np.asarray(R1_OD)
    cur = g.back_cache_context(od, 24, 1600, "us3006249_ex2")
    assert g.back_cache_context_ok(dict(cur), cur)
    assert g.back_cache_context_ok(g.back_cache_context(od * (1 + 1e-14), 24, 1600, "us3006249_ex2"), cur)
    bad_od = od.copy()
    bad_od[3] += 0.01
    for stored in (g.back_cache_context(bad_od, 24, 1600, "us3006249_ex2"),
                   g.back_cache_context(od, 25, 1600, "us3006249_ex2"),
                   g.back_cache_context(od, 24, 1200, "us3006249_ex2"),
                   g.back_cache_context(od, 24, 1600, "other"),
                   g.back_cache_context(od[:-1], 24, 1600, "us3006249_ex2"),
                   None, {}, {"seed": 24}):
        assert not g.back_cache_context_ok(stored, cur)


# ------------------------------------------------------------------ real files
# s37 REPIN: the shipped file is now the v3 retrace, so _artifacts.KERNELS_SHA256 is the v3 back-block sha;
# the 0.5.3 (v1/v2) back block these tests compare against is pinned here as a literal.
V1_KERNELS_SHA256 = {
    "35": "827a4473fa5858ac98051c88e050a797601a35a530decd9472187d5fd2b89629",
    "50": "3ee0545c80784b007fc480f722cf87cd037ccdbeb54ce228f71762f9db778308",
}


def _pins(name):
    src = (ROOT / "summicron" / "render" / "_artifacts.py").read_text()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None:
            tg = n.targets if isinstance(n, ast.Assign) else [n.target]
            if any(isinstance(t, ast.Name) and t.id == name for t in tg):
                return ast.literal_eval(n.value)
    raise AssertionError(name)


def _load(d, lens):
    p = d / LENS_FILES[lens]
    if not p.exists():
        pytest.skip(f"{p} absent")
    return np.load(p, allow_pickle=False)


@pytest.mark.parametrize("d", [SHIP_DIR, V2_DIR, V3_DIR], ids=["shipped", "v2", "v3"])
@pytest.mark.parametrize("lens", ["35", "50"])
def test_real_files_pass_far_and_front_gates(d, lens):
    z = _load(d, lens)
    k = z["kernels"]
    assert g.gb_far_ok(sha(k[:, -1]), sha(k[:, 0]), lens)
    assert g.gb_front_ok(str(z["kernels_front_sha256"]), lens, _pins("KERNELS_FRONT_SHA256"))
    assert sha(z["kernels_front"]) == str(z["kernels_front_sha256"])


@pytest.mark.parametrize("lens", ["35", "50"])
def test_real_v3_back_grid_and_gb_na(lens):
    z = _load(V3_DIR, lens)
    od = np.asarray(z["object_distances_m"], dtype=np.float64)
    assert od[-1] == 20.0 and od[0] == 0.7
    assert np.allclose(od, R1_OD, atol=5e-5)
    assert np.allclose(g.back_axes_from_diopters(parse(R1), FOCUS, FAR), od, rtol=1e-12, atol=0)
    bd = [float(v) for v in z["back_diopters"]]
    assert np.allclose(bd[:-1], [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2], rtol=1e-12)
    # the v3 back block is not the v1 block: a custom list is N/A against the shipped (no back_diopters) file
    assert sha(z["kernels"]) != V1_KERNELS_SHA256[lens]
    assert g.gb_status(bd, False, None) == "N/A"
    # after REPIN the shipped file would store back_diopters = bd and the pin = this sha: real comparison
    assert g.gb_status(bd, True, bd) is True


@pytest.mark.parametrize("lens", ["35", "50"])
def test_real_v2_default_list_is_not_custom(lens):
    z = _load(V2_DIR, lens)
    assert sha(z["kernels"]) == V1_KERNELS_SHA256[lens]
    assert "back_diopters" not in z.files
    assert g.gb_status(None, True, None) is True
