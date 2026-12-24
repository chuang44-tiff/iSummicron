"""s41: ``--pitch-mult`` in the PSF builder (stored-pitch multiplier; mult 1 = today's build).
The build script is imported with a stub ``_lens_common`` (no optiland)."""
from __future__ import annotations

import importlib.util
import json
import sys
import types
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = ROOT / "scripts" / "build_psf"
BUILD_PY = BUILD_DIR / "build_raytrace_tensor.py"
if not (BUILD_DIR / "_gates.py").is_file():
    pytest.skip("scripts/build_psf absent (release tree)", allow_module_level=True)
sys.path.insert(0, str(BUILD_DIR))


@pytest.fixture
def brt(monkeypatch):
    stub = types.ModuleType("_lens_common")
    stub.be = None
    stub.PATENT_JSON = "stub-lens35.json"
    stub.HALF_FIELD_DEG = 14.2775
    stub.load_lens = lambda p: (json.loads(Path(p).read_text()) if Path(p).is_file() else {})
    monkeypatch.setitem(sys.modules, "_lens_common", stub)
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("_s41_build_raytrace_tensor", str(BUILD_PY))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _run(brt, monkeypatch, *extra):
    argv = ["build", "--fu", "0.4", "--out", "x.npz", "--lens-key", "k", "--lens", "a.json",
            "--patent-lens", "b.json", *extra]   # exits right after parsing (patent-lens differs)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit):
        brt.main()


def test_default_corpus_ref_is_5712(brt):
    assert brt.CORPUS_REF == 5712


def test_mult_1_and_default_keep_5712(brt, monkeypatch):
    _run(brt, monkeypatch)
    assert brt.CORPUS_REF == 5712
    _run(brt, monkeypatch, "--pitch-mult", "1")
    assert brt.CORPUS_REF == 5712


def test_mult_2_halves_corpus_ref(brt, monkeypatch):
    _run(brt, monkeypatch, "--pitch-mult", "2")
    assert brt.CORPUS_REF == 2856


def test_mult_3_rejected(brt, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["build", "--fu", "0.4", "--out", "x", "--pitch-mult", "3"])
    with pytest.raises(SystemExit) as ei:
        brt.main()
    assert ei.value.code == 2


def test_meta_dict_unchanged_at_mult_1_and_two_keys_at_mult_2(brt):
    import numpy as np

    base = {"efl_mm": np.array(85.0), "kernel_box": np.array(183, dtype=np.int64)}
    m1 = brt.apply_pitch_meta(dict(base), 1)
    assert m1.keys() == base.keys() and all(np.array_equal(m1[k], base[k]) for k in base)
    m2 = brt.apply_pitch_meta(dict(base), 2)
    assert set(m2) - set(base) == {"corpus_ref_long_edge", "pitch_mult"}
    assert int(m2["corpus_ref_long_edge"]) == 2856 and int(m2["pitch_mult"]) == 2
    assert m2["pitch_mult"].dtype == np.int64 and m2["corpus_ref_long_edge"].dtype == np.int64
    assert "apply_pitch_meta(meta, a.pitch_mult)" in BUILD_PY.read_text()   # main() uses it


def test_lens_json_is_clean_and_registered_id():
    d = json.loads((BUILD_DIR / "lenses" / "petzval85.json").read_text())
    assert d["lens_id"] == "petzval85"
    text = json.dumps(d).lower()
    assert "spike" not in text and "throwaway" not in text
    assert "--pitch-mult 2" in d["build_env"]
    assert d["half_field_deg"] == 5.9819
