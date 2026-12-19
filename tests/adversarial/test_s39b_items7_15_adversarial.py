"""s39b items 7-15 adversarial (FAST): release registry reads, G-B-FAR derived from the shipped npz,
provenance file md5.

Everything synthetic lives in ``tmp_path``; the real ``summicron/_artifacts`` is only read.
The builder half does NOT import ``build_raytrace_tensor`` (that needs the optiland env and is
skipped in ``isummicron``); it AST-extracts ``shipped_far_digests`` / ``read_artifact_pins`` and
execs them with ``ROOT`` pointed at ``tmp_path``, so the wrong-polarity fixtures run in FAST.
Spec: doc/plan/phase2/section39_lens-registry/locked-spec-s39b-final.md items 7, 10, 11, 13; G7-G9.
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import zipfile
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
REL = ROOT / "scripts" / "release"
BUILD_DIR = ROOT / "scripts" / "build_psf"
if not (REL / "release_checks.py").is_file():
    pytest.skip("scripts/release not present (public tree)", allow_module_level=True)
sys.path.insert(0, str(REL))
import privacy_gate as pg  # noqa: E402
import release_checks as rc  # noqa: E402

HAVE_BUILD = (BUILD_DIR / "_gates.py").is_file()
needs_build = pytest.mark.skipif(not HAVE_BUILD, reason="scripts/build_psf absent (release tree)")
if HAVE_BUILD:
    sys.path.insert(0, str(BUILD_DIR))
    import _gates as g  # noqa: E402

LJ = "scripts/build_psf/lenses"
NAMES = {"35": "psf_lens35_a_fu0.4.npz", "50": "psf_lens50_b_fu0.4.npz", "petz": "psf_lenspetz_c_fu0.4.npz"}
BENCH_KEY = {"35": "TENSOR_MD5", "50": "TENSOR_MD5_50"}


# ── synthetic release stage ──────────────────────────────────────────────────
def _npz_bytes(cite: str) -> bytes:
    buf = io.BytesIO()
    np.savez(buf, kernels=np.zeros((2, 3, 5, 5), np.float32), radial_edges=np.zeros(3),
             defocus_ratios=np.zeros(3), lens_citation=np.array(cite))
    return buf.getvalue()


def _md5(b: bytes) -> str:
    return hashlib.md5(b).hexdigest()


def _stage(tmp: Path, keys=("35", "50", "petz"), registry_src=None, extra=None) -> tuple[Path, dict]:
    t = tmp / "stage"
    for d in ("summicron/render", pg.ARTIFACT_DIR, LJ, "summicron/psf_model"):
        (t / d).mkdir(parents=True, exist_ok=True)
    md5 = {}
    for k in keys:
        b = _npz_bytes(f"cite_{k}")
        (t / pg.ARTIFACT_DIR / NAMES[k]).write_bytes(b)
        md5[k] = _md5(b)
        (t / LJ / f"lens_{k}.json").write_text(json.dumps({"lens_id": k, "citation": f"cite_{k}"}))
    reg = {k: NAMES[k] for k in keys}
    src = registry_src if registry_src is not None else f"LENS_ARTIFACTS: dict[str, str] = {reg!r}\n"
    (t / pg.ARTIFACTS_PY).write_text(src + f"_ARTIFACT_NAME = {NAMES['35']!r}\n")
    ex = {NAMES[k]: md5[k] for k in keys if k != "35"} if extra is None else extra
    (t / pg.BENCH_PY).write_text(
        f'TENSOR_MD5 = "{md5["35"]}"\nTENSOR_MD5_50 = "{md5["50"]}"\nEXTRA_ARTIFACT_MD5 = {ex!r}\n'
        f'G1_MD5 = "{"1" * 32}"\nON_MD5 = "{"2" * 32}"\nLENS50_MD5 = "{"3" * 32}"\n')
    (t / "environment-optiland.yml").write_text("name: x\n")
    (t / "summicron/psf_model/ray_kernel.py").write_text("x = 1\n")
    (t / "summicron/__init__.py").write_text('__version__ = "0.5.4"\n')
    (t / "pyproject.toml").write_text('[project]\nname = "isummicron"\nversion = "0.5.4"\n')
    (t / "CHANGELOG.md").write_text("# Changelog\n\n## [0.5.4]\n")
    return t, md5


def _ledger(md5, keys=("35", "50", "petz"), none_for=("petz",)):
    return {f"{pg.ARTIFACT_DIR}/{NAMES[k]}": (None if k in none_for else BENCH_KEY[k], md5[k]) for k in keys}


def _lines(fn, ns) -> list[str]:
    buf = io.StringIO()
    with redirect_stdout(buf):
        fn(ns)
    return buf.getvalue().splitlines()


def _status(lines, name):
    hits = [ln.split(" ", 1)[0] for ln in lines if ln.split(" ", 1)[-1].split(":")[0] == name]
    assert len(hits) == 1, (name, lines)
    return hits[0]


def _three(tmp, monkeypatch, **kw):
    t, md5 = _stage(tmp, **kw)
    monkeypatch.setattr(pg, "LENS_NPZ", _ledger(md5))
    return t, md5


# ── 1. release: registry AST read ────────────────────────────────────────────
def test_registry_annotated_literal_is_read(tmp_path):
    t, _ = _stage(tmp_path)
    assert rc.registry_map(t) == NAMES


@pytest.mark.parametrize("src", [
    "LENS_ARTIFACTS = dict(a='psf_lensa_x.npz')\n",                 # non-literal
    "LENS_ARTIFACTS = {'35': 1, '50': 'b.npz'}\n",                  # non-str value
    "LENS_ARTIFACTS = {35: 'a.npz'}\n",                              # non-str key
    "LENS_ARTIFACTS = {}\n",                                         # empty
    "LENS_ARTIFACTS = ['a.npz']\n",                                  # not a dict
    "LENS_ARTIFACTS = {'35': 'a.npz'\n",                             # syntax error
    "def f():\n    LENS_ARTIFACTS = {'35': 'a.npz'}\n",              # not module level
])
def test_registry_unreadable_forms_are_none(tmp_path, src):
    t, _ = _stage(tmp_path, registry_src=src)
    assert rc.registry_map(t) is None and rc.registry_npz(t) is None
    assert rc.registry_problems(t)


def test_registry_missing_file_is_none(tmp_path):
    t, _ = _stage(tmp_path)
    (t / pg.ARTIFACTS_PY).unlink()
    assert rc.registry_map(t) is None and rc.registry_problems(t)


def test_registry_duplicate_dict_keys_follow_runtime(tmp_path):
    # {"35": A, "35": B} is {"35": B} at import too; the AST read must agree with the runtime
    t, _ = _stage(tmp_path, registry_src="LENS_ARTIFACTS = {'35': 'x.npz', '35': %r}\n" % NAMES["35"])
    assert rc.registry_map(t) == {"35": NAMES["35"]}


def test_registry_defined_twice_as_literals_refused(tmp_path):
    # TL9 tightening: was "last wins"; a doubly-assigned (or augmented) LENS_ARTIFACTS is now unreadable
    for src in (f"LENS_ARTIFACTS = {{'35': 'old.npz'}}\nLENS_ARTIFACTS = {NAMES!r}\n",
                f"LENS_ARTIFACTS = {NAMES!r}\nLENS_ARTIFACTS |= {{'x': 'x.npz'}}\n"):
        t, _ = _stage(tmp_path, registry_src=src)
        assert rc.registry_map(t) is None and rc.registry_problems(t)


def test_registry_literal_then_nonliteral_reassignment_fails_closed(tmp_path, monkeypatch):
    src = (f"LENS_ARTIFACTS = {NAMES!r}\n"
           "LENS_ARTIFACTS = {k: v for k, v in LENS_ARTIFACTS.items() if k != 'petz'}\n")
    t, _ = _three(tmp_path, monkeypatch, registry_src=src)
    ns: dict = {}
    exec(compile(src, "a", "exec"), ns)
    runtime = ns["LENS_ARTIFACTS"]
    assert runtime != NAMES                               # what an import sees: two lenses
    # the release gate must not certify the three-lens set the runtime does not have
    assert rc.registry_map(t) is None                     # TL9: any later rebinding makes the registry unreadable
    assert rc.lens_layout_problems(t) or rc.registry_problems(t)


def test_registry_nonliteral_reassignment_adding_a_key_still_fails_layout(tmp_path, monkeypatch):
    # stale literal has 2 keys, the stage/ledger 3: the stage-set check catches it (fail closed)
    src = (f"LENS_ARTIFACTS = {{'35': {NAMES['35']!r}, '50': {NAMES['50']!r}}}\n"
           f"LENS_ARTIFACTS = dict(LENS_ARTIFACTS, petz={NAMES['petz']!r})\n")
    t, _ = _three(tmp_path, monkeypatch, registry_src=src)
    # TL9: the augmented/rebound registry is now unreadable, so the layout fails closed even earlier
    assert rc.registry_map(t) is None
    assert rc.lens_layout_problems(t) or rc.registry_problems(t)


# ── 1. release: ledger ───────────────────────────────────────────────────────
def test_ledger_mixed_shapes_three_lenses_pass(tmp_path, monkeypatch):
    t, md5 = _stage(tmp_path)
    for none_for in ((), ("petz",), ("50", "petz")):
        if "petz" not in none_for:
            led = _ledger(md5, ("35", "50"), none_for)
            led[f"{pg.ARTIFACT_DIR}/{NAMES['petz']}"] = (None, md5["petz"])
        else:
            led = _ledger(md5, none_for=none_for)
        monkeypatch.setattr(pg, "LENS_NPZ", led)
        assert rc.lens_layout_problems(t) == [], none_for
        for k in NAMES:
            assert rc.pin_of(t, t / pg.ARTIFACT_DIR / NAMES[k]) == md5[k]


@pytest.mark.parametrize("extra", [
    {},                                                           # EXTRA has no line for petz
    {NAMES["50"]: "x"},                                           # malformed sibling -> whole dict unreadable
    "differs",                                                    # line present, wrong md5
])
def test_ledger_none_key_missing_or_differing_extra_fails(tmp_path, monkeypatch, extra):
    t, md5 = _stage(tmp_path, extra={})
    if extra == "differs":
        extra = {NAMES["50"]: md5["50"], NAMES["petz"]: "0" * 32}
    elif extra:
        extra = {**extra, NAMES["petz"]: md5["petz"]}
    (t / pg.BENCH_PY).write_text((t / pg.BENCH_PY).read_text().replace(
        "EXTRA_ARTIFACT_MD5 = {}", f"EXTRA_ARTIFACT_MD5 = {extra!r}"))
    monkeypatch.setattr(pg, "LENS_NPZ", _ledger(md5))
    probs = rc.lens_layout_problems(t)
    assert any(NAMES["petz"] in p and "not the reviewed md5" in p for p in probs), probs


def test_ledger_none_key_extra_nonliteral_fails(tmp_path, monkeypatch):
    t, md5 = _three(tmp_path, monkeypatch)
    b = t / pg.BENCH_PY
    b.write_text(b.read_text().replace("EXTRA_ARTIFACT_MD5 = {", "EXTRA_ARTIFACT_MD5 = dict({") .replace(
        "}\nG1_MD5", "})\nG1_MD5"))
    assert any("not the reviewed md5" in p for p in rc.lens_layout_problems(t))


def test_stage_extra_npz_not_in_registry_fails(tmp_path, monkeypatch):
    t, md5 = _three(tmp_path, monkeypatch)
    (t / pg.ARTIFACT_DIR / "psf_lensstray_x.npz").write_bytes(_npz_bytes("s"))
    probs = rc.lens_layout_problems(t)
    assert any("npz set" in p for p in probs) and any("registry npz set" in p for p in probs), probs


def test_registry_entry_without_ledger_line_fails(tmp_path, monkeypatch):
    t, md5 = _stage(tmp_path)
    monkeypatch.setattr(pg, "LENS_NPZ", _ledger(md5, ("35", "50"), none_for=()))
    probs = rc.lens_layout_problems(t)
    assert any("registry npz set" in p for p in probs), probs
    assert rc.pin_of(t, t / pg.ARTIFACT_DIR / NAMES["petz"]) is None


# ── 1. release: cmd_pins / cmd_wheel fail closed on an unreadable registry ───
UNREADABLE = "LENS_ARTIFACTS = dict(LENS={'35': 'x'})\n"


def _pins_ns(t):
    return argparse.Namespace(stage=str(t), version="0.5.4", facts_out=None)


@pytest.mark.parametrize("readable", [True, False])
def test_cmd_pins_registry_line(tmp_path, monkeypatch, readable):
    t, _ = _three(tmp_path, monkeypatch, registry_src=None if readable else UNREADABLE)
    assert (rc.lens_layout_problems(t) == []) is True     # the judgment call: layout skips the registry check
    lines = _lines(rc.cmd_pins, _pins_ns(t))
    assert _status(lines, "G-pins staged registry readable") == ("PASS" if readable else "FAIL")
    if readable:
        assert not [ln for ln in lines if ln.startswith("FAIL")], lines


def _wheel(t: Path, tmp: Path, npz_names) -> Path:
    whl = tmp / "isummicron-0.5.4-py3-none-any.whl"
    with zipfile.ZipFile(whl, "w") as z:
        for p in sorted((t / "summicron").rglob("*")):
            if p.is_file():
                rel = p.relative_to(t).as_posix()
                if rel.endswith(".npz") and Path(rel).name not in npz_names:
                    continue
                z.writestr(rel, p.read_bytes())
        z.writestr("isummicron-0.5.4.dist-info/METADATA", "Version: 0.5.4\nLicense-File: LICENSE\n")
    return whl


@pytest.mark.parametrize("readable", [True, False])
def test_cmd_wheel_registry_lines(tmp_path, monkeypatch, readable):
    t, _ = _three(tmp_path, monkeypatch, registry_src=None if readable else UNREADABLE)
    whl = _wheel(t, tmp_path, set(NAMES.values()))
    ns = argparse.Namespace(wheel=str(whl), stage=str(t), version="0.5.4", unzip=str(tmp_path / "unz"))
    lines = _lines(rc.cmd_wheel, ns)
    want = "PASS" if readable else "FAIL"
    assert _status(lines, "G-npz staged registry readable") == want
    assert _status(lines, "G-npz wheel carries exactly the registry tensors") == want


def test_cmd_wheel_missing_registry_tensor_fails(tmp_path, monkeypatch):
    t, _ = _three(tmp_path, monkeypatch)
    whl = _wheel(t, tmp_path, {NAMES["35"], NAMES["50"]})
    ns = argparse.Namespace(wheel=str(whl), stage=str(t), version="0.5.4", unzip=str(tmp_path / "unz"))
    lines = _lines(rc.cmd_wheel, ns)
    assert _status(lines, "G-npz wheel carries exactly the registry tensors") == "FAIL"


# ── 1. release: lens-jsons ───────────────────────────────────────────────────
def _lens_jsons_cli(t):
    return subprocess.run([sys.executable, str(REL / "release_checks.py"), "lens-jsons", str(t)],
                          capture_output=True, text=True)


def test_lens_jsons_id_type_and_reserved(tmp_path):
    t, _ = _stage(tmp_path)
    (t / LJ / "lens_35.json").write_text(json.dumps({"lens_id": 35, "citation": "cite_35"}))
    (t / LJ / "custom.json").write_text(json.dumps({"lens_id": "custom", "citation": "c"}))
    (t / LJ / "list.json").write_text(json.dumps(["35"]))
    (t / LJ / "str.json").write_text(json.dumps("35"))
    (t / LJ / "spaced.json").write_text(json.dumps({"lens_id": " 35"}))
    out = rc.lens_jsons(t)
    assert out == [f"{LJ}/lens_50.json", f"{LJ}/lens_petz.json"], out


def test_lens_jsons_subdirectory_not_selected(tmp_path):
    t, _ = _stage(tmp_path)
    (t / LJ / "sub").mkdir()
    (t / LJ / "sub" / "deep.json").write_text(json.dumps({"lens_id": "petz", "citation": "cite_petz"}))
    assert not any("sub/" in p for p in rc.lens_jsons(t))


def test_lens_jsons_bom_json_not_selected_and_f5_fails(tmp_path):
    t, _ = _stage(tmp_path)
    p = t / LJ / "lens_petz.json"
    p.write_bytes(b"\xef\xbb\xbf" + p.read_bytes())
    assert f"{LJ}/lens_petz.json" not in rc.lens_jsons(t)
    lines = _lines(rc.cmd_facts, argparse.Namespace(stage=str(t)))
    f5 = [ln for ln in lines if " F5 some shipped lens json" in ln]
    assert f5 and f5[0].startswith("FAIL"), lines


def test_lens_jsons_symlink(tmp_path):
    t, _ = _stage(tmp_path)
    outside = tmp_path / "outside.json"
    outside.write_text(json.dumps({"lens_id": "petz", "citation": "cite_petz"}))
    (t / LJ / "lens_petz.json").unlink()
    os.symlink(outside, t / LJ / "lens_petz.json")
    # the subcommand prints it; the publication gate refuses symlinks (privacy_gate P2), so it cannot ship
    assert f"{LJ}/lens_petz.json" in rc.lens_jsons(t)
    src = (REL / "privacy_gate.py").read_text()
    assert 'rep.fail("P2", rel, "symlink")' in src


@pytest.mark.parametrize("kind", ["dir", "dangling"])
def test_lens_jsons_oserror_entry_never_a_silent_success(tmp_path, kind):
    t, _ = _stage(tmp_path)
    bad = t / LJ / "aaa.json"
    if kind == "dir":
        bad.mkdir()
    else:
        os.symlink(tmp_path / "nowhere.json", bad)
    r = _lens_jsons_cli(t)
    # TL9: one clean FAIL line, non-zero exit, no traceback, no partial list
    assert r.returncode != 0 and r.stdout.strip() == ""
    assert "FAIL" in r.stderr and "Traceback" not in r.stderr, r.stderr
    assert len(r.stderr.strip().splitlines()) == 1


def test_lens_jsons_duplicate_lens_id_both_printed(tmp_path):
    # documented behaviour (not a gate): two JSONs claiming one registry key both qualify
    t, _ = _stage(tmp_path)
    (t / LJ / "zz_second_35.json").write_text(json.dumps({"lens_id": "35", "citation": "cite_35"}))
    out = rc.lens_jsons(t)
    assert f"{LJ}/lens_35.json" in out and f"{LJ}/zz_second_35.json" in out


# ── 2. builder FAR: extracted builder helpers ────────────────────────────────
def _builder_fns(root: Path) -> dict:
    src = (BUILD_DIR / "build_raytrace_tensor.py").read_text()
    tree = ast.parse(src)
    fns = [n for n in tree.body if isinstance(n, ast.FunctionDef)
           and n.name in ("shipped_far_digests", "read_artifact_pins")]
    assert len(fns) == 2
    ns = {"np": np, "hashlib": hashlib, "ROOT": root}
    exec(compile(ast.Module(body=fns, type_ignores=[]), "build_raytrace_tensor.py", "exec"), ns)
    return ns


def sha32(a) -> str:
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float32).tobytes()).hexdigest()


REAL35 = ROOT / "summicron" / "_artifacts" / "psf_lens35_us3006249_fu0.4.npz"
REAL50 = ROOT / "summicron" / "_artifacts" / "psf_lens50_doublegauss_fu0.4.npz"


@pytest.fixture(scope="module")
def real35():
    if not REAL35.is_file():
        pytest.skip("shipped 35 npz absent")
    with np.load(REAL35, allow_pickle=False) as z:
        return z["kernels"], z["kernels_front"]


def _ship(root: Path, name: str, **arrays) -> None:
    d = root / "summicron" / "_artifacts"
    d.mkdir(parents=True, exist_ok=True)
    np.savez(d / name, **arrays)


BACK_LIST = [0.1, 0.2]
FRONT = {"35": "f" * 64, "50": "e" * 64, "newlens": "d" * 64}


def _gates(key, far_sha, d0_block, shipped_far, reg):
    return g.assemble_gb_gates(BACK_LIST, True, None, far_sha, g.D0_DELTA_SHA256, FRONT[key], key, FRONT,
                               d0_block=d0_block, lens_artifacts=reg, shipped_far=shipped_far)


@needs_build
def test_wrong_polarity_positive_control(tmp_path, real35):
    k, kf = real35
    _ship(tmp_path, "x.npz", kernels=k, kernels_front=kf)
    for key in ("35", "newlens"):
        reg = {key: "x.npz"}
        sf = _builder_fns(tmp_path)["shipped_far_digests"](reg)
        assert sf[key] == g.FAR_NODE_SHA256["35"]
        assert _gates(key, sha32(k[:, -1]), k[:, 0], sf, reg)["G-B-FAR"] is True


@needs_build
@pytest.mark.parametrize("fixture", ["reversed_D", "d0_as_far", "front_back_swap", "transposed"])
def test_wrong_polarity_shipped_npz_never_passes(tmp_path, real35, fixture):
    k, kf = real35
    if fixture == "reversed_D":
        arrays = dict(kernels=np.ascontiguousarray(k[:, ::-1]), kernels_front=kf)
    elif fixture == "d0_as_far":
        kk = k.copy()
        kk[:, -1] = k[:, 0]
        arrays = dict(kernels=kk, kernels_front=kf)
    elif fixture == "front_back_swap":
        arrays = dict(kernels=kf, kernels_front=k)
    else:
        kk = k.copy()
        kk[:, -1] = np.ascontiguousarray(k[:, -1].transpose(0, 2, 1))
        arrays = dict(kernels=kk, kernels_front=kf)
    _ship(tmp_path, "x.npz", **arrays)
    honest_far, honest_d0 = sha32(k[:, -1]), k[:, 0]
    # literal key: C1 hard fail
    reg = {"35": "x.npz"}
    sf = _builder_fns(tmp_path)["shipped_far_digests"](reg)
    assert sf["35"] is not None and sf["35"] != g.FAR_NODE_SHA256["35"]
    with pytest.raises(SystemExit, match="G-B-FAR literal != shipped npz far node for lens 35"):
        _gates("35", honest_far, honest_d0, sf, reg)
    # non-literal key, honest rebuild: G-B-FAR False
    reg = {"newlens": "x.npz"}
    sf = _builder_fns(tmp_path)["shipped_far_digests"](reg)
    assert _gates("newlens", honest_far, honest_d0, sf, reg)["G-B-FAR"] is False
    # non-literal key, the rebuild has the same wrong polarity: still not a PASS where d0 moved
    if fixture in ("reversed_D", "front_back_swap"):
        bad = arrays["kernels"]
        assert _gates("newlens", sha32(bad[:, -1]), bad[:, 0], sf, reg)["G-B-FAR"] is False


@needs_build
def test_degenerate_far_equals_d0_delta_rejected(tmp_path):
    delta = np.zeros((12, 3, 5, 5), np.float32)
    delta[:, :, 2, 2] = 1.0
    _ship(tmp_path, "x.npz", kernels=delta, kernels_front=np.full((12, 12, 7, 7), 1 / 49, np.float32))
    reg = {"newlens": "x.npz"}
    sf = _builder_fns(tmp_path)["shipped_far_digests"](reg)
    assert sf["newlens"] == sha32(delta[:, 0])            # the "far node" is the d0 delta
    # TL9b: d0_sha is the build's own d0 sha, as the builder passes it
    d0_own = sha32(delta[:, 0])
    out = g.assemble_gb_gates(BACK_LIST, True, None, sha32(delta[:, -1]), d0_own, FRONT["newlens"], "newlens",
                              FRONT, d0_block=delta[:, 0], lens_artifacts=reg, shipped_far=sf)
    assert out["G-B-FAR"] is False


@needs_build
def test_far_digest_float64_or_transposed_bytes_never_match(real35):
    k, _ = real35
    far = k[:, -1]
    assert not np.array_equal(far, far.transpose(0, 2, 1))   # the PSF is not symmetric, so the test bites
    d64 = hashlib.sha256(np.ascontiguousarray(far, dtype=np.float64).tobytes()).hexdigest()
    dT = sha32(far.transpose(0, 2, 1))
    for wrong in (d64, dT):
        assert wrong != g.FAR_NODE_SHA256["35"]
        assert g.gb_far_ok(wrong, g.D0_DELTA_SHA256, "35", k[:, 0]) is False
        assert g.gb_far_ok(sha32(far), g.D0_DELTA_SHA256, "35", k[:, 0], far_ref=wrong) is False
        with pytest.raises(SystemExit, match="literal != shipped"):
            g.resolve_far_ref("35", {"35": wrong}, {"35": "x.npz"})


@needs_build
def test_float64_and_fortran_stored_npz_hash_as_float32(tmp_path, real35):
    # pinned behaviour (reported): the builder casts to float32 C order before hashing, so a float64 or
    # Fortran-ordered shipped file yields the float32 digest; dtype is policed by the loader/contract tests.
    k, kf = real35
    _ship(tmp_path, "d.npz", kernels=k.astype(np.float64), kernels_front=kf)
    _ship(tmp_path, "f.npz", kernels=np.asfortranarray(k), kernels_front=kf)
    sf = _builder_fns(tmp_path)["shipped_far_digests"]({"d": "d.npz", "f": "f.npz"})
    assert sf["d"] == sf["f"] == g.FAR_NODE_SHA256["35"]


@needs_build
@pytest.mark.parametrize("kind", ["v1", "truncated", "zero", "directory", "pickled", "missing", "npy"])
def test_c2_bad_shipped_npz_hard_fails(tmp_path, kind):
    d = tmp_path / "summicron" / "_artifacts"
    d.mkdir(parents=True)
    k = np.random.default_rng(0).random((12, 3, 5, 5)).astype(np.float32)
    p = d / "x.npz"
    if kind == "v1":
        np.savez(p, kernels=k)
    elif kind == "truncated":
        np.savez(p, kernels=k, kernels_front=k)
        p.write_bytes(p.read_bytes()[: p.stat().st_size // 2])
    elif kind == "zero":
        p.write_bytes(b"")
    elif kind == "directory":
        p.mkdir()
    elif kind == "pickled":
        np.savez(p, kernels=np.array([k], dtype=object), kernels_front=k)
    elif kind == "npy":
        np.save(d / "y.npy", k)
        (d / "y.npy").rename(p)
    reg = {"newlens": "x.npz"}
    sf = _builder_fns(tmp_path)["shipped_far_digests"](reg)
    assert sf == {"newlens": None}
    with pytest.raises(SystemExit, match=r"^FAIL: G-B-FAR: shipped npz for lens newlens missing/unreadable/v1$"):
        _gates("newlens", sha32(k[:, -1]), None, sf, reg)
    # a literal key with a bad npz is a C2 hard fail too, never a silent fallback to the literal
    reg = {"35": "x.npz"}
    sf = _builder_fns(tmp_path)["shipped_far_digests"](reg)
    with pytest.raises(SystemExit, match="shipped npz for lens 35 missing/unreadable/v1"):
        _gates("35", g.FAR_NODE_SHA256["35"], None, sf, reg)


@needs_build
def test_c1_literal_key_registered_to_the_other_lens_npz(tmp_path):
    if not REAL50.is_file():
        pytest.skip("shipped 50 npz absent")
    with np.load(REAL50, allow_pickle=False) as z:
        _ship(tmp_path, "x.npz", kernels=z["kernels"], kernels_front=z["kernels_front"])
    reg = {"35": "x.npz"}
    sf = _builder_fns(tmp_path)["shipped_far_digests"](reg)
    assert sf["35"] == g.FAR_NODE_SHA256["50"]
    with pytest.raises(SystemExit, match="^FAIL: G-B-FAR literal != shipped npz far node for lens 35$"):
        _gates("35", g.FAR_NODE_SHA256["35"], None, sf, reg)


@needs_build
def test_real_tree_builder_digests_equal_literals():
    fns = _builder_fns(ROOT)
    reg = fns["read_artifact_pins"]("LENS_ARTIFACTS")
    sf = fns["shipped_far_digests"](reg)
    for key in g.FAR_NODE_SHA256:
        assert g.resolve_far_ref(key, sf, reg) == g.FAR_NODE_SHA256[key]


@needs_build
def test_c3_first_build_refused_for_registry_only_key_even_without_npz():
    for args in (("newlens", "newlens", True, 2, True, {}, {}, {"newlens": "gone.npz"}),
                 ("newlens", "newlens", True, 2, False, {}, {}, {"newlens": "gone.npz"})):
        with pytest.raises(SystemExit, match="first-build refused"):
            g.check_lens_identity(*args)


@needs_build
def test_far_pin_waiver_is_per_key_not_per_table():
    # LENS_ARTIFACTS exists (for another key): an unlisted key with a custom back list still STOPs on FAR
    with pytest.raises(SystemExit, match="FAR_NODE_SHA256"):
        g.check_lens_identity("newlens", "newlens", False, 2, True, {"newlens": "a"}, {"newlens": "b"},
                              {"other": "o.npz"})
    with pytest.raises(SystemExit, match="no G-B-FAR / G-B-FRONT pin"):
        g.assemble_gb_gates(BACK_LIST, True, None, "a" * 64, g.D0_DELTA_SHA256, FRONT["newlens"], "newlens",
                            FRONT, lens_artifacts={"other": "o.npz"}, shipped_far={"newlens": "a" * 64})


@needs_build
def test_c5_wording_exact():
    reg = {"35": "a", "50": "b", "newlens": "c"}
    want = ("G-B-FAR (self-consistency: the rebuild reproduces the shipped far node; "
            "not an independent pin)")
    assert g.gb_far_wording("newlens", reg) == want
    assert g.gb_far_wording("35", reg) == g.gb_far_wording("50", reg) == "G-B-FAR"
    assert g.gb_far_wording(35, reg) == "G-B-FAR"
    assert g.gb_far_wording("newlens", ()) == "G-B-FAR"            # outside the registry: literal rules
    assert "self-consistency" not in g.gb_far_wording("35", {"35": "a"})


# ── 3. provenance: a registry key with no M1 md5 is a FAIL ────────────────────
def _load_prov():
    spec = importlib.util.spec_from_file_location(
        "_prov_copy_s39b_adv", ROOT / "tests" / "unit" / "test_artifact_provenance.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_provenance_key_without_extra_md5_fails_not_skips(monkeypatch):
    from summicron.render import _artifacts as art
    monkeypatch.setitem(art.LENS_ARTIFACTS, "fakelens", "psf_lensfakelens_x.npz")
    prov = _load_prov()
    assert "fakelens" in prov._KEYS and not prov._FILE_MD5["fakelens"]
    with pytest.raises(AssertionError, match="M1"):
        prov.test_file_md5("fakelens")


def test_provenance_key_reads_extra_md5(monkeypatch):
    from summicron.render import _artifacts as art
    from summicron.render import _bench
    monkeypatch.setitem(art.LENS_ARTIFACTS, "fakelens", "psf_lensfakelens_x.npz")
    monkeypatch.setitem(_bench.EXTRA_ARTIFACT_MD5, "psf_lensfakelens_x.npz", "c" * 32)
    prov = _load_prov()
    assert prov._FILE_MD5["fakelens"] == "c" * 32
    assert prov._FILE_MD5["35"] == _bench.TENSOR_MD5 and prov._FILE_MD5["50"] == _bench.TENSOR_MD5_50


def test_provenance_lens50_extra_disagreeing_fails(monkeypatch):
    from summicron.render import _artifacts as art
    from summicron.render import _bench
    monkeypatch.setitem(_bench.EXTRA_ARTIFACT_MD5, art.LENS_ARTIFACTS["50"], "0" * 32)
    prov = _load_prov()
    with pytest.raises(AssertionError):
        prov.test_lens50_bench_pins_agree()
