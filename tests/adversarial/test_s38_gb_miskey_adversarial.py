"""Adversarial: foreign kernels keyed as lens 35 must never pass G-B."""
from __future__ import annotations

import ast
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from tests.fixtures.lenses import write_newlens

ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = ROOT / "scripts" / "build_psf"
LENS_JSON: Path          # an unpinned lens, written per module by _newlens_file
if not (BUILD_DIR / "_gates.py").is_file():
    pytest.skip("scripts/build_psf absent (release tree)", allow_module_level=True)
sys.path.insert(0, str(BUILD_DIR))
import _gates as g  # noqa: E402


@pytest.fixture(scope="module", autouse=True)
def _newlens_file(tmp_path_factory):
    global LENS_JSON
    LENS_JSON = write_newlens(tmp_path_factory.mktemp("newlens"))

ARTIFACTS = ROOT / "summicron" / "_artifacts"


def pins(name):
    src = (ROOT / "summicron" / "render" / "_artifacts.py").read_text()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None:
            tg = n.targets if isinstance(n, ast.Assign) else [n.target]
            if any(isinstance(t, ast.Name) and t.id == name for t in tg):
                return ast.literal_eval(n.value)
    raise AssertionError(name)


def sha32(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float32).tobytes()).hexdigest()


def gates_keyed_as_35(npz: Path, custom: bool) -> dict:
    with np.load(npz, allow_pickle=False) as z:
        k, kf = z["kernels"], z["kernels_front"]
    return g.assemble_gb_gates(
        [0.1, 0.2] if custom else None, sha32(k) == pins("KERNELS_SHA256")["35"], None,
        sha32(k[:, -1]), sha32(k[:, 0]), sha32(kf), "35", pins("KERNELS_FRONT_SHA256"))


def test_lens35_file_keyed_as_35_is_the_control():
    npz = ARTIFACTS / "psf_lens35_us3006249_fu0.4.npz"
    assert gates_keyed_as_35(npz, False) == {"G-B": True}


FOREIGN = [ARTIFACTS / "psf_lens50_doublegauss_fu0.4.npz"]


@pytest.mark.parametrize("npz", FOREIGN, ids=["lens50"])
@pytest.mark.parametrize("custom", [False, True])
def test_foreign_kernels_keyed_as_35_hard_fail(npz, custom):
    if not npz.is_file():
        pytest.skip(f"{npz.name} not built here")
    r = gates_keyed_as_35(npz, custom)
    assert not g.gates_pass(r), r
    assert "G-B-D0" not in r
    if custom:
        assert r["G-B-FAR"] is False and r["G-B-FRONT"] is False
    else:
        assert r["G-B"] is False


@pytest.mark.parametrize("npz", [ARTIFACTS / "psf_lens35_us3006249_fu0.4.npz", *FOREIGN],
                         ids=["lens35", "lens50"])
def test_d0_block_check_on_real_tensors(npz):
    if not npz.is_file():
        pytest.skip(f"{npz.name} not built here")
    with np.load(npz, allow_pickle=False) as z:
        k = z["kernels"]
    assert g.strict_delta_block(k[:, 0])
    assert not g.strict_delta_block(k[:, 1])      # a traced node is never a delta


def test_new_lens_json_cannot_be_keyed_as_35():
    lens_id = json.loads(LENS_JSON.read_text())["lens_id"]
    with pytest.raises(SystemExit, match="lens_id"):
        g.check_lens_identity("35", lens_id, False, 2, True, pins("KERNELS_SHA256"),
                              pins("KERNELS_FRONT_SHA256"))


@pytest.mark.parametrize("bad", ["35 ", "035", "Newlens", "newlens "])
def test_near_miss_keys_are_refused(bad):
    with pytest.raises(SystemExit):
        g.check_lens_identity(bad, "newlens", True, 2, True, {}, {})
