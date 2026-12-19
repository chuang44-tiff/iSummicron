"""TL11: strict per-key lens_id check (helper + F5), with mutation proofs."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
REL = ROOT / "scripts" / "release"
if not (REL / "release_checks.py").is_file():
    pytest.skip("scripts/release not present (public tree)", allow_module_level=True)
sys.path.insert(0, str(REL))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import release_checks as rc  # noqa: E402
import test_s39b_release_checks as T  # noqa: E402

from summicron.render._artifacts import LENS_ARTIFACTS  # noqa: E402

LENSES = ROOT / "scripts" / "build_psf" / "lenses"


def _paths(d: Path):
    return sorted(d.glob("*.json"))


def test_real_tree_passes():
    assert {"35", "50"} <= set(LENS_ARTIFACTS)
    # the Petzval json (lens_id "petzval35") is not shipped yet, so it is not a registry key: the one allowed stray
    paths = [p for p in _paths(LENSES) if json.loads(p.read_text()).get("lens_id") != "petzval35" or "petzval35" in LENS_ARTIFACTS]
    assert rc.lens_id_problems(list(LENS_ARTIFACTS), paths) == []


def test_mutation_dummy_key_reusing_citation_fails(tmp_path):
    d = tmp_path / "lenses"
    shutil.copytree(LENSES, d)
    cite = json.loads((LENSES / "us3006249_ex2.json").read_text())["citation"]
    (d / "dummy.json").write_text(json.dumps({"citation": cite}))
    probs = rc.lens_id_problems([*LENS_ARTIFACTS, "99"], _paths(d))
    assert any("'99'" in p and "no lens json" in p for p in probs), probs
    # duplicate lens_id 35
    (d / "dup35.json").write_text(json.dumps({"lens_id": "35", "citation": cite}))
    probs = rc.lens_id_problems(list(LENS_ARTIFACTS), _paths(d))
    assert any("'35'" in p and "2 lens jsons" in p for p in probs), probs
    # lens_id not in the registry
    (d / "x77.json").write_text(json.dumps({"lens_id": "77"}))
    probs = rc.lens_id_problems(list(LENS_ARTIFACTS), _paths(d))
    assert any("'77'" in p and "not a registry key" in p for p in probs), probs
    assert probs == sorted(probs)


def test_unparseable_json_is_a_problem(tmp_path):
    (tmp_path / "bad.json").write_text("{")
    assert any("unreadable" in p for p in rc.lens_id_problems(["35"], _paths(tmp_path)))


def test_f5_end_to_end_citation_reuse_fails(tmp_path):
    name = "F5 every registry key has exactly one lens json by lens_id"
    t, _ = T._stage(tmp_path)
    assert T._facts(t).get(name) == "PASS"
    shutil.rmtree(tmp_path / "stage")
    # petz has no lens_id json, but a JSON reusing its citation keeps the citation checks green
    t, _ = T._stage(tmp_path, json_keys=("35", "50"), extra_json={"dup.json": {"citation": "cite_petz"}})
    f5 = T._facts(t)
    assert f5.get(name) == "FAIL", f5
