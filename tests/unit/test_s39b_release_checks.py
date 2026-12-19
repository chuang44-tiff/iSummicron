"""s39b items 7 and 10: ``release_checks`` derives the lens set from the staged registry (FAST).

Every stage here is synthetic (tmp_path), so the tests do not depend on the real lens JSONs
or the real npz files. The staged ``_artifacts.py`` is only ever AST-read, never imported.
"""
from __future__ import annotations

import hashlib
import io
import json
import subprocess
import sys
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest

REL = Path(__file__).resolve().parents[2] / "scripts" / "release"
if not (REL / "release_checks.py").is_file():
    pytest.skip("scripts/release not present (public tree)", allow_module_level=True)
sys.path.insert(0, str(REL))
import privacy_gate as pg  # noqa: E402
import release_checks as rc  # noqa: E402

KEYS = ("35", "50", "petz")
NAMES = {"35": "psf_lens35_a_fu0.4.npz", "50": "psf_lens50_b_fu0.4.npz", "petz": "psf_lenspetz_c_fu0.4.npz"}
LENS_JSON_DIR = "scripts/build_psf/lenses"


def _npz_bytes(cite: str) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, kernels=np.zeros((2, 3, 5, 5), np.float32), radial_edges=np.zeros(3),
             defocus_ratios=np.zeros(3), lens_citation=np.array(cite))
    return buf.getvalue()


def _md5(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def _stage(tmp: Path, keys=KEYS, json_keys=None, extra_json=None, registry_keys=None) -> tuple[Path, dict]:
    """A synthetic stage: npz + one JSON per key, registry/_bench literals. Returns (stage, {key: md5})."""
    t = tmp / "stage"
    (t / "summicron/render").mkdir(parents=True)
    (t / "summicron/_artifacts").mkdir(parents=True)
    (t / LENS_JSON_DIR).mkdir(parents=True)
    md5 = {}
    for k in keys:
        b = _npz_bytes(f"cite_{k}")
        (t / pg.ARTIFACT_DIR / NAMES[k]).write_bytes(b)
        md5[k] = _md5(b)
    reg = {k: NAMES[k] for k in (registry_keys if registry_keys is not None else keys)}
    (t / pg.ARTIFACTS_PY).write_text(
        f"LENS_ARTIFACTS: dict[str, str] = {reg!r}\n_ARTIFACT_NAME = {NAMES['35']!r}\n")
    for k in (keys if json_keys is None else json_keys):
        (t / LENS_JSON_DIR / f"lens_{k}.json").write_text(json.dumps({"lens_id": k, "citation": f"cite_{k}"}))
    for rel, doc in (extra_json or {}).items():
        (t / LENS_JSON_DIR / rel).write_text(json.dumps(doc))
    extra = {NAMES[k]: md5[k] for k in keys if k not in ("35",)}
    (t / pg.BENCH_PY).write_text(
        f'TENSOR_MD5 = "{md5["35"]}"\nTENSOR_MD5_50 = "{md5["50"]}"\nEXTRA_ARTIFACT_MD5 = {extra!r}\n'
        f'G1_MD5 = "{"1" * 32}"\nON_MD5 = "{"2" * 32}"\nLENS50_MD5 = "{"3" * 32}"\n')
    (t / "environment-optiland.yml").write_text("name: x\n")
    (t / "summicron/psf_model").mkdir(parents=True)
    (t / "summicron/psf_model/ray_kernel.py").write_text("x = 1\n")
    return t, md5


def _ledger(md5, keys=KEYS, none_for=("petz",)):
    return {f"{pg.ARTIFACT_DIR}/{NAMES[k]}": (None if k in none_for else
                                              {"35": "TENSOR_MD5", "50": "TENSOR_MD5_50"}[k], md5[k]) for k in keys}


def _facts(stage: Path) -> dict[str, str]:
    """F5 lines of ``cmd_facts`` as {check name: PASS|FAIL}."""
    ns = type("A", (), {"stage": str(stage)})()
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc.cmd_facts(ns)
    out = {}
    for line in buf.getvalue().splitlines():
        status, _, rest = line.partition(" ")
        if rest.startswith("F5 "):
            out[rest.split(":")[0]] = status
    return out


def test_registry_npz_is_read_from_the_staged_file(tmp_path):
    t, _ = _stage(tmp_path)
    assert rc.registry_npz(t) == {f"{pg.ARTIFACT_DIR}/{n}" for n in NAMES.values()}
    (t / pg.ARTIFACTS_PY).write_text("DEFAULT_LENS = '35'\n")
    assert rc.registry_npz(t) is None
    assert rc.registry_problems(t)
    (t / pg.ARTIFACTS_PY).unlink()
    assert rc.registry_npz(t) is None


def test_layout_passes_on_a_three_lens_stage(tmp_path, monkeypatch):
    t, md5 = _stage(tmp_path)
    monkeypatch.setattr(pg, "LENS_NPZ", _ledger(md5))
    assert rc.lens_layout_problems(t) == []
    assert rc.registry_problems(t) == []


def test_layout_accepts_both_ledger_shapes(tmp_path, monkeypatch):
    t, md5 = _stage(tmp_path, keys=("35", "50"))
    two_none = _ledger(md5, ("35", "50"), none_for=())
    monkeypatch.setattr(pg, "LENS_NPZ", two_none)
    assert rc.lens_layout_problems(t) == []
    for k in ("35", "50"):
        p = t / pg.ARTIFACT_DIR / NAMES[k]
        assert rc.pin_of(t, p) == md5[k]
    # a None bench key reads EXTRA_ARTIFACT_MD5 (the 50 file is listed there in _stage)
    monkeypatch.setattr(pg, "LENS_NPZ", _ledger(md5, ("35", "50"), none_for=("50",)))
    assert rc.lens_layout_problems(t) == []


def test_layout_fails_on_registry_stage_ledger_mismatch(tmp_path, monkeypatch):
    # registry names a lens whose npz is not in the stage
    t, md5 = _stage(tmp_path / "a", keys=("35", "50"), registry_keys=("35", "50", "petz"))
    monkeypatch.setattr(pg, "LENS_NPZ", _ledger(md5, ("35", "50"), none_for=()))
    assert any("registry npz set" in p for p in rc.lens_layout_problems(t))
    # stage and ledger have three, the registry two
    t, md5 = _stage(tmp_path / "b", registry_keys=("35", "50"))
    monkeypatch.setattr(pg, "LENS_NPZ", _ledger(md5))
    assert any("registry npz set" in p for p in rc.lens_layout_problems(t))


def test_none_key_with_missing_extra_md5_fails_never_skips(tmp_path, monkeypatch):
    t, md5 = _stage(tmp_path)
    monkeypatch.setattr(pg, "LENS_NPZ", _ledger(md5))
    bench = t / pg.BENCH_PY
    bench.write_text(bench.read_text().replace("EXTRA_ARTIFACT_MD5", "EXTRA_OTHER"))
    assert any("not the reviewed md5" in p for p in rc.lens_layout_problems(t))


def test_f5_passes_on_a_three_lens_stage(tmp_path):
    t, _ = _stage(tmp_path)
    f5 = _facts(t)
    assert f5 and set(f5.values()) == {"PASS"}, f5


def test_f5_fails_when_the_third_json_is_missing(tmp_path):
    t, _ = _stage(tmp_path, json_keys=("35", "50"))
    f5 = _facts(t)
    assert any(v == "FAIL" and "citation" in k for k, v in f5.items()), f5


def test_lens_jsons_lists_only_registry_keyed_files(tmp_path):
    t, _ = _stage(tmp_path, extra_json={"stray.json": {"lens_id": "zzz", "citation": "c"},
                                        "noid.json": {"citation": "c"}})
    (t / LENS_JSON_DIR / "bad.json").write_text("{not json")
    assert rc.lens_jsons(t) == [f"{LENS_JSON_DIR}/lens_{k}.json" for k in sorted(KEYS)]
    r = subprocess.run([sys.executable, str(REL / "release_checks.py"), "lens-jsons", str(t)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    printed = r.stdout.split()
    assert printed == rc.lens_jsons(t)
    assert not any("stray" in p or "noid" in p or "bad" in p for p in printed)


def test_lens_jsons_prints_nothing_without_a_registry(tmp_path):
    t, _ = _stage(tmp_path)
    (t / pg.ARTIFACTS_PY).unlink()
    assert rc.lens_jsons(t) == []


def _stage_with_patent_cites(tmp: Path, extra_cite) -> Path:
    t, _ = _stage(tmp)
    cites = {"35": "ray-traced from the expired US patent 3,006,249, Example II, using optiland",
             "50": "50 mm f/2 double-Gauss, optiland sample",
             "petz": "ray-traced from the expired US patent 2,500,046, using optiland"}
    for k, c in cites.items():
        (t / pg.ARTIFACT_DIR / NAMES[k]).write_bytes(_npz_bytes(c))
        (t / LENS_JSON_DIR / f"lens_{k}.json").write_text(json.dumps({"lens_id": k, "citation": c}))
    if extra_cite is not None:
        (t / LENS_JSON_DIR / "extra.json").write_text(json.dumps({"lens_id": "35", "citation": extra_cite}))
    return t


STRAY_NAME = "F5 every shipped lens json citation is a tensor's or credits the patent"


@pytest.mark.parametrize("cite", ["not from US patent 1,234,567",
                                  "from US patent 3,006,249 and US patent 1,234,567",
                                  "no patent at all"])
def test_f5_stray_citation_naming_an_unnamed_patent_fails(tmp_path, cite):
    t = _stage_with_patent_cites(tmp_path, cite)
    assert _facts(t)[STRAY_NAME] == "FAIL"


def test_f5_json_citation_crediting_a_tensor_patent_passes(tmp_path):
    t = _stage_with_patent_cites(tmp_path, "see US patent 2,500,046 (Petzval)")
    assert _facts(t)[STRAY_NAME] == "PASS"
    assert _facts(_stage_with_patent_cites(tmp_path / "b", None))[STRAY_NAME] == "PASS"


REAL_ART = Path(__file__).resolve().parents[2] / "summicron" / "_artifacts"
REAL_LENS_JSON = Path(__file__).resolve().parents[2] / LENS_JSON_DIR


@pytest.mark.skipif(not list(REAL_ART.glob("*.npz")), reason="real lens artifacts absent")
def test_f5_real_shipped_json_citations_are_each_a_tensors():
    tensor = {str(np.load(q)["lens_citation"]) for q in REAL_ART.glob("*.npz")}
    cites = {json.loads(q.read_text(encoding="utf-8"))["citation"] for q in REAL_LENS_JSON.glob("*.json")}
    assert len(cites) == 3 and cites <= tensor
