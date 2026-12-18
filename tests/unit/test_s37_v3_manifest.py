"""s37 A2: the committed v3 tensor manifest is repo-relative, consistent and matches the bytes."""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
MAN = ROOT / "doc/plan/phase2/section37_back-retrace-054/tensors-v3-manifest.json"
V3 = ROOT / "runs/s37/tensors/v3clean"
sys.path.insert(0, str(ROOT / "scripts" / "s37"))

if not MAN.is_file():
    pytest.skip("doc/plan tensors-v3-manifest.json absent (release tree)", allow_module_level=True)

needs_runs = pytest.mark.skipif(not (V3 / "manifest.json").is_file(), reason="runs/s37 tensors absent")


@pytest.fixture(scope="module")
def man():
    return json.loads(MAN.read_text())


def test_no_absolute_paths():
    t = MAN.read_text()
    for bad in ("/Vol" + "umes", "/Users", "~/"):
        assert bad not in t


def test_lens_keys(man):
    assert set(man["lenses"]) == {"35", "50"}


@pytest.mark.skipif(not (ROOT / "scripts/s37/_s37common.py").is_file(), reason="scripts/s37 absent (release tree)")
def test_v3_entries_accepts():
    import _s37common as C
    ents = C.v3_entries(MAN)
    assert set(ents) == {"35", "50"}


def test_g_b_na_and_structure(man):
    for e in man["lenses"].values():
        assert e["gates"]["G-B"] == "N/A"
        assert "gate_record_note" in e
        assert e["seed"] == 24 and e["rays_grid"] == 1600
        assert e["back_box"] == 183 and e["front_box"] in (251, 243)
        assert e["kernels_front_equals_053"] is True
        assert not e["command"].startswith("/") and ("/Vol" + "umes") not in e["command"]
        assert "cd ." in e["command"] and "--back-diopters" in e["command"]
        sd = e["signed_diopters"]
        assert len(sd) == 23 and sd[10] == 0.0
        assert np.allclose(sd[:10], -np.array(e["back_diopters"][::-1]))
        assert len(e["back_diopters"]) == 10 and len(e["object_distances_m"]) == 11


def test_privacy_nothing_tracked_named_8286():
    r = subprocess.run(["git", "-C", str(ROOT), "ls-files"], capture_output=True, text=True)
    assert r.returncode == 0
    assert not [ln for ln in r.stdout.splitlines() if "8286" in ln]


@needs_runs
def test_keys_agree_with_run_manifest(man):
    run = json.loads((V3 / "manifest.json").read_text())["tensors"]
    for lens, e in man["lenses"].items():
        for k in ("file", "md5", "kernels_sha256", "kernels_front_sha256"):
            assert e[k] == run[lens][k]


@needs_runs
def test_shas_match_bytes(man):
    for e in man["lenses"].values():
        p = V3 / e["file"]
        assert hashlib.md5(p.read_bytes()).hexdigest() == e["md5"]
        assert hashlib.sha256(p.read_bytes()).hexdigest() == e["npz_sha256"]
        with np.load(p, allow_pickle=False) as z:
            h = lambda a: hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()  # noqa: E731
            assert h(z["kernels"]) == e["kernels_sha256"]
            assert h(z["kernels_front"]) == e["kernels_front_sha256"]
            assert h(z["kernels"][:, -1]) == e["far_node_sha256"]
            assert h(z["kernels"][:, 0]) == e["d0_delta_sha256"]
            assert np.allclose(z["object_distances_m"], e["object_distances_m"])
            assert np.allclose(z["signed_diopters"], e["signed_diopters"])


@needs_runs
def test_copy_md5(man):
    for e in man["lenses"].values():
        c = ROOT / e["copies"][0]["path"] / e["file"]
        if not c.is_file():
            pytest.skip("v3-copy absent")
        assert hashlib.md5(c.read_bytes()).hexdigest() == e["md5"]
