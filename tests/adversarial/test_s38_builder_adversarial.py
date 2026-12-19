"""s38 WP-A adversarial: ``--lens-key`` / ``--first-build`` identity, ``G-B-D0``, ``gates_pass``,
the s38 transition-ceilings reader and public wording. Synthetic inputs and monkeypatching only
(no optiland, no ray trace).
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import re
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = ROOT / "scripts" / "build_psf"
BUILD_PY = BUILD_DIR / "build_raytrace_tensor.py"
S38_DIR = ROOT / "scripts" / "s38"
LENS_JSON = BUILD_DIR / "lenses" / "us2500046_fig2.json"
LENS35_JSON = BUILD_DIR / "lenses" / "us3006249_ex2.json"
P1_NPZ = ROOT / "runs" / "s38" / "tensor" / "psf_lenspetzval35_us2500046_fu0.4.npz"
if not (BUILD_DIR / "_gates.py").is_file() or not S38_DIR.is_dir():
    pytest.skip("scripts/build_psf or scripts/s38 absent (release tree)", allow_module_level=True)
sys.path.insert(0, str(BUILD_DIR))
import _gates as g  # noqa: E402

FRONT = "0.1,0.2,0.3,0.4,0.6,0.8,1.0,1.2,1.4,1.6,1.8,2.0"
BACK_LIST = [0.1, 0.2, 0.3]


def pins(name):
    src = (ROOT / "summicron" / "render" / "_artifacts.py").read_text()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None:
            tg = n.targets if isinstance(n, ast.Assign) else [n.target]
            if any(isinstance(t, ast.Name) and t.id == name for t in tg):
                return ast.literal_eval(n.value)
    raise AssertionError(name)


# These tests model the P1 state (petzval35 not yet pinned); since P3 the registry carries it.
KP = {k: v for k, v in pins("KERNELS_SHA256").items() if k in ("35", "50")}
FP = {k: v for k, v in pins("KERNELS_FRONT_SHA256").items() if k in ("35", "50")}


def delta_block(box=183, r=12):
    d = np.zeros((r, box, box), dtype=np.float32)
    d[:, box // 2, box // 2] = 1.0
    return d


def fb_gates(key="petzval35", block=None, kernels_pins=None, front_pins=None):
    return g.assemble_gb_gates(BACK_LIST, False, None, "a" * 64, "0" * 64, "b" * 64, key,
                               FP if front_pins is None else front_pins, first_build=True,
                               kernels_pins=KP if kernels_pins is None else kernels_pins,
                               d0_block=delta_block() if block is None else block)


# --------------------------------------------------------------------------- build script harness
@pytest.fixture
def brt(monkeypatch):
    stub = types.ModuleType("_lens_common")
    stub.be = None
    stub.PATENT_JSON = "stub-lens35.json"
    stub.HALF_FIELD_DEG = 14.2775
    stub.load_lens = lambda p: (json.loads(Path(p).read_text()) if Path(p).is_file() else {})
    monkeypatch.setitem(sys.modules, "_lens_common", stub)
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("_s38_adv_build_raytrace_tensor", str(BUILD_PY))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _real_pins = mod.read_artifact_pins
    # P1 state: the builder sees the registry without the (since P3) shipped petzval35 entry
    mod.read_artifact_pins = lambda name: {k: v for k, v in _real_pins(name).items() if k != "petzval35"}
    return mod


class _Reached(Exception):
    pass


def run_main(brt, monkeypatch, tmp_path, *extra):
    """Run ``main()`` until ``shipped_axes`` (after every argument / identity check)."""
    argv = ["b", "--fu", "0.4", "--out", str(tmp_path / "out" / "t.npz"), "--schema", "2",
            "--front-diopters", FRONT, *extra]
    monkeypatch.setattr(sys, "argv", argv)

    def stop(back_d=None):
        raise _Reached()

    monkeypatch.setattr(brt, "shipped_axes", stop)
    brt.main()


def lens_file(tmp_path, **fields):
    p = tmp_path / "lens.json"
    p.write_text(json.dumps(fields))
    return str(p)


def refused(brt, monkeypatch, tmp_path, *extra) -> str:
    with pytest.raises(SystemExit) as e:
        run_main(brt, monkeypatch, tmp_path, *extra)
    assert not (tmp_path / "out").exists()
    return str(e.value)


# --------------------------------------------------------------------------- key spelling
@pytest.mark.parametrize("key", ["35 ", " 35", "035", "35.0", "50\n", "35​"])
def test_adv_padded_shipped_key_cannot_first_build(key):
    with pytest.raises(SystemExit):
        g.check_lens_identity(key, key, True, 2, True, KP, FP)


@pytest.mark.parametrize("key", ["", "*", "default"])
def test_adv_empty_or_wildcard_key_refused(key):
    with pytest.raises(SystemExit):
        g.check_lens_identity(key, key, True, 2, True, KP, FP)


def test_adv_case_variant_of_a_pinned_key_cannot_first_build():
    kp = {**KP, "petzval35": "c" * 64}
    fp = {**FP, "petzval35": "d" * 64}
    with pytest.raises(SystemExit):
        g.check_lens_identity("Petzval35", "Petzval35", True, 2, True, kp, fp)


def test_adv_padded_key_refused_by_main(brt, monkeypatch, tmp_path):
    lj = lens_file(tmp_path, lens_id="35 ")
    refused(brt, monkeypatch, tmp_path, "--lens", lj, "--lens-key", "35 ", "--first-build")


@pytest.mark.parametrize("key", ["50x", "35mm", "50_alt", "351", "3_5", "85"])
def test_adv_digit_first_new_key_refused(brt, monkeypatch, tmp_path, key):
    """A render suffix ``_lens50x`` contains ``_lens50``: a new id starts with a letter."""
    with pytest.raises(SystemExit, match="invalid --lens-key"):
        g.check_lens_identity(key, key, True, 2, True, KP, FP)
    with pytest.raises(SystemExit, match="invalid --lens-key"):
        fb_gates(key=key)
    lj = lens_file(tmp_path, lens_id=key)
    assert "invalid --lens-key" in refused(brt, monkeypatch, tmp_path, "--lens", lj,
                                           "--lens-key", key, "--first-build")


# --------------------------------------------------------------------------- first-build / pins
def test_adv_first_build_without_key_refused_in_gates_and_main(brt, monkeypatch, tmp_path):
    with pytest.raises(SystemExit, match="requires --lens-key"):
        g.check_lens_identity(None, None, True, 2, True, KP, FP)
    assert "--lens-key" in refused(brt, monkeypatch, tmp_path, "--lens", str(LENS_JSON),
                                   "--first-build")


@pytest.mark.parametrize("table", ["KERNELS_SHA256", "KERNELS_FRONT_SHA256", "FAR_NODE_SHA256"])
def test_adv_first_build_refused_when_pinned_in_exactly_one_table(monkeypatch, table):
    kp, fp = dict(KP), dict(FP)
    {"KERNELS_SHA256": kp, "KERNELS_FRONT_SHA256": fp}.get(table, {})["petzval35"] = "e" * 64
    if table == "FAR_NODE_SHA256":
        monkeypatch.setitem(g.FAR_NODE_SHA256, "petzval35", "e" * 64)
    with pytest.raises(SystemExit, match="first-build refused"):
        g.check_lens_identity("petzval35", "petzval35", True, 2, True, kp, fp)
    with pytest.raises(SystemExit, match="first-build refused"):
        fb_gates(kernels_pins=kp, front_pins=fp)


def test_adv_far_pinned_but_no_kernels_pin_is_a_stop(monkeypatch):
    monkeypatch.setitem(g.FAR_NODE_SHA256, "petzval35", "e" * 64)
    with pytest.raises(SystemExit, match="G-B STOP.*KERNELS_SHA256"):
        g.check_lens_identity("petzval35", "petzval35", False, 2, True, KP, FP)


def test_adv_kernels_pinned_but_no_far_pin_is_a_stop_for_custom_back():
    kp, fp = {**KP, "petzval35": "c" * 64}, {**FP, "petzval35": "d" * 64}
    with pytest.raises(SystemExit, match="FAR_NODE_SHA256"):
        g.check_lens_identity("petzval35", "petzval35", False, 2, True, kp, fp)
    with pytest.raises(SystemExit, match="G-B STOP"):
        g.assemble_gb_gates(BACK_LIST, True, None, "a" * 64, "0" * 64, "d" * 64, "petzval35", fp,
                            kernels_pins=kp)


def test_adv_assemble_first_build_needs_the_kernels_table():
    """A first build that omits kernels_pins must not be treated as 'no back pin exists'."""
    with pytest.raises((SystemExit, TypeError)):
        g.assemble_gb_gates(BACK_LIST, False, None, "a" * 64, "0" * 64, "b" * 64, "petzval35", FP,
                            first_build=True, d0_block=delta_block())


@pytest.mark.parametrize("key", ["35", "50"])
@pytest.mark.parametrize("custom", [None, BACK_LIST])
def test_adv_shipped_key_never_first_builds_in_assemble(key, custom):
    with pytest.raises(SystemExit, match="first-build refused"):
        g.assemble_gb_gates(custom, True, None, "a" * 64, "0" * 64, "b" * 64, key, FP,
                            first_build=True, kernels_pins={}, d0_block=delta_block())


def test_adv_miskeyed_35_with_custom_back_cannot_pass():
    """Foreign (Petzval) bytes keyed '35': G-B is N/A under a custom list (s37 rule), so the
    exit hinges on G-B-FAR / G-B-FRONT. Both must fail and the build must not pass."""
    out = g.assemble_gb_gates(BACK_LIST, False, None, "f" * 64, g.D0_DELTA_SHA256, "b" * 64,
                              "35", FP)
    assert out["G-B"] == "N/A" and out["G-B-FAR"] is False and out["G-B-FRONT"] is False
    assert not g.gates_pass(out)
    out = g.assemble_gb_gates(None, False, None, "f" * 64, g.D0_DELTA_SHA256, "b" * 64, "35", FP)
    assert out == {"G-B": False} and not g.gates_pass(out)


# --------------------------------------------------------------------------- EFL vs key
def test_adv_efl_near_35_never_borrows_lens35_pin_when_keyed(brt):
    assert brt.gb_expected_sha(35.2, None) == (KP["35"], "35")          # today's EFL path
    with pytest.raises(SystemExit, match="G-B STOP"):
        brt.gb_expected_sha(35.2, "petzval35")
    with pytest.raises(SystemExit, match="G-B STOP"):
        brt.gb_expected_sha(35.0, "petzval35")


# --------------------------------------------------------------------------- --patent-lens / lens_id
def test_adv_patent_lens_35_with_petzval_key_refused(brt, monkeypatch, tmp_path):
    msg = refused(brt, monkeypatch, tmp_path, "--lens", str(LENS_JSON), "--lens-key", "petzval35",
                  "--first-build", "--patent-lens", str(LENS35_JSON))
    assert "--patent-lens" in msg


def test_adv_patent_lens_alone_with_key_becomes_lens(brt, monkeypatch, tmp_path):
    """No --lens: --patent-lens is the lens; it is still identity-checked."""
    with pytest.raises(_Reached):
        run_main(brt, monkeypatch, tmp_path, "--patent-lens", str(LENS_JSON),
                 "--lens-key", "petzval35", "--first-build")
    other = tmp_path / "second"
    other.mkdir()
    assert "lens_id" in refused(brt, monkeypatch, other, "--patent-lens", str(LENS35_JSON),
                                "--lens-key", "petzval35", "--first-build")


def test_adv_symlinked_patent_lens_is_the_same_file(brt, monkeypatch, tmp_path):
    link = tmp_path / "alias.json"
    link.symlink_to(LENS_JSON)
    with pytest.raises(_Reached):
        run_main(brt, monkeypatch, tmp_path, "--lens", str(LENS_JSON), "--patent-lens", str(link),
                 "--lens-key", "petzval35", "--first-build")


@pytest.mark.parametrize("fields", [{}, {"lens_id": None}, {"lens_id": "petzval50"},
                                    {"lens_id": "petzval35 "}, {"lens_id": "PETZVAL35"},
                                    {"lens_id": 35}, {"lens_id": ["petzval35"]}])
def test_adv_json_lens_id_missing_null_or_mismatched_refused(brt, monkeypatch, tmp_path, fields):
    lj = lens_file(tmp_path, **fields)
    assert "lens_id" in refused(brt, monkeypatch, tmp_path, "--lens", lj, "--lens-key",
                                "petzval35", "--first-build")


def test_adv_int_lens_id_does_not_match_string_key_35():
    with pytest.raises(SystemExit, match="lens_id"):
        g.check_lens_identity("35", 35, False, 2, True, KP, FP)


# --------------------------------------------------------------------------- G-B-D0
@pytest.mark.parametrize("box", [183, 251])
def test_adv_d0_rejects_near_deltas(box):
    c = box // 2
    d = delta_block(box)
    negzero = d.copy()
    negzero[3, 0, 0] = np.float32(-0.0)
    ulp = d.copy()
    ulp[5, c, c] = np.nextafter(np.float32(1.0), np.float32(2.0))
    tiny = d.copy()
    tiny[0, 0, 0] = np.float32(1e-45)
    big_endian = d.astype(">f4")
    uniform = np.full_like(d, 1.0 / (box * box))
    nan = d.copy()
    nan[2, 1, 1] = np.nan
    for bad in (negzero, ulp, tiny, big_endian, uniform, nan, d.transpose(1, 0, 2),
                np.zeros_like(d), d.tolist()):
        out = fb_gates(block=bad)
        assert out["G-B-D0"] is False and not g.gates_pass(out)


def test_adv_d0_accepts_noncontiguous_view_of_true_delta():
    big = np.zeros((12, 183, 183, 2), dtype=np.float32)
    big[:, 91, 91, 0] = 1.0
    out = fb_gates(block=big[..., 0])
    assert out["G-B-D0"] is True


def test_adv_pinned_path_d0_follows_the_tensor_box(monkeypatch):
    d = delta_block(201)
    d0_sha = hashlib.sha256(np.ascontiguousarray(d).tobytes()).hexdigest()
    assert fb_gates(block=d)["G-B-D0"] is True                     # first build: PASS at 201
    monkeypatch.setitem(g.FAR_NODE_SHA256, "petzval35", "e" * 64)
    out = g.assemble_gb_gates(BACK_LIST, True, None, "e" * 64, d0_sha, "d" * 64, "petzval35",
                              {**FP, "petzval35": "d" * 64}, kernels_pins={**KP, "petzval35": "c"},
                              d0_block=d)
    assert out["G-B-FAR"] is True


# --------------------------------------------------------------------------- gates_pass
@pytest.mark.parametrize("bad", ["n/a", "NA", "N/A ", " N/A", "PASS", "True", "", None, 0,
                                 np.bool_(False), np.str_("FAIL")])
def test_adv_gates_pass_only_exact_na_is_skipped(bad):
    assert not g.gates_pass({"G-B": "N/A", "G-B-FAR": "N/A", "G-B-FRONT": "N/A",
                             "G-B-D0": True, "G-X": bad})
    assert g.gate_label(bad) == "FAIL"


def test_adv_first_build_d0_is_a_bool_never_na():
    out = fb_gates()
    assert type(out["G-B-D0"]) is bool and out["G-B-D0"] is True
    assert set(out) == {"G-B", "G-B-FAR", "G-B-FRONT", "G-B-D0"}
    assert not g.gates_pass({**out, "G-B-D0": False})


# --------------------------------------------------------------------------- transition ceilings
@pytest.fixture
def probe(monkeypatch):
    if not (ROOT / "scripts" / "s37" / "_s37common.py").is_file():
        pytest.skip("scripts/s37 absent")
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("_s38_adv_probe", str(S38_DIR / "probe_transition.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


REC = {"scenes": {"ramp_lpetzval35": {"metrics": {"tent_ratio": 9.0}}}}


@pytest.mark.parametrize("ceil", [
    {"ramp": {"Petzval35": {"tent_ratio_max": 1.0}}},
    {"ramp": {"petzval35 ": {"tent_ratio_max": 1.0}}},
    {"ramp ": {"petzval35": {"tent_ratio_max": 1.0}}},
    {"*": {"petzval35": {"tent_ratio_max": 1.0}}},
    {"ramp": {"35": {"tent_ratio_max": 100.0}}},
])
def test_adv_typo_or_foreign_key_never_passes_when_approved(probe, ceil):
    failed = probe.judge(REC, {"status": "APPROVED", "ceilings": ceil})[1]
    assert failed, "a typo'd / foreign ceilings entry must not count as a pass"


def test_adv_star_as_metric_key_is_refused(probe):
    with pytest.raises(probe.C.HardFailure):
        probe.judge(REC, {"status": "APPROVED", "ceilings": {"ramp": {"petzval35": {"*": 1}}}})


def test_adv_star_inside_a_list_entry_is_refused(probe):
    with pytest.raises(probe.C.HardFailure, match="refused"):
        probe.lens_ceilings({"ceilings": {"ramp": ["*"]}}, "ramp")


@pytest.mark.parametrize("status", ["Approved", "APPROVED ", "approved", None])
def test_adv_unknown_status_is_refused_not_report_only(probe, status):
    doc = {"status": status, "ceilings": {"ramp": {"petzval35": {"tent_ratio_max": 1.0}}}}
    try:
        _, failed = probe.judge(REC, doc)
    except probe.C.HardFailure:
        return
    assert failed


# --------------------------------------------------------------------------- public wording
# Public wording: no real inventor, assignee, agent or brand token may be written in the repo
# (NOTICE excepted), so the banned list is sha256 digests of lower-cased words.
NAME_DIGESTS = frozenset((
    "059e8127089a55a0039e95ce551f5636648932d6c7ce398eec0858e48a9fe641",
    "161f96d6e80ece2ecd2c30b1bc5e7f79976ecb5fe55904d53f7dd1438efe6136",
    "16427945e3b12075e95ee27ad8f7ef458bf38cab72170ea923068f3aa6f32d37",
    "53a9d65d3627dbc70170af8d57e84d024746c6726a66a4e151e80a831754f33a",
    "61413e815a8902290d8c6be1a1cbf05a51ea88b8712128d2063392e6611422fb",
    "78921cb5cc3ef08ee9dd5d3067ebad142e0cacf32ed977945b8094a9e241e027",
    "79097b5dae740b17c5a6e9c39a249c025ed5ad3ba71f67afbaee1977ac3305b7",
    "7a5356659c5b128bf2a1cfa958aca12b66573ecc89e0089dd5a74018541868aa",
    "8035d8fcda16dd82aec43ce936f4fd71059402a9d11257318f898de406528dba",
    "81ec791fecfffa4445e85f6500a465283bef4a2eec2b90311e2642702553f1cc",
    "8617821153030d8b274f6c42c5acd0cc20ae79d556f007e9ceecee0f5e13cf2a",
    "96faa4ced997530c3ea19293764e0993b43094b48486648678eb21ee1dcc4ce8",
    "9e6c79c364d0d534122130b3d4d1f9c4d7016b7a18142a11bed88c938cb67961",
    "bf895aabe88c0ae1ab6755a829bb039f81b9234ceafe1af92a84b4cf2697d042",
    "c5f975b35c72cfe2da72009c9866a7ce5eafadce57af395c9c1b6c94b383ed2c",
    "e4120ffe88f8d1665162e8dea356130af9a5fef699ec620627e879a9c7178bca",
    "e794f4fb2e1046278e1e035c816e1bf33cae7ffb0086457a99d455e111837011",
    "71ef3d033ff50fc4e046e588210bc6332d48710be8663d6739a6eafd85c290dc",
    "e749a5bb66ed7ad181fedf4fd97f1db663f4d6371a94e1409a8a3d825b591803",
    "d631fd6389b463eaccf5fd9288feecf22f63dea47b1ce8b950def69a257c59af",
    "34e049b1c46aa37d88ad6d669e54dab4112eed8621565605495e54643fd00025",
    "3c8114090f8eb34f72e461e35d065cec14683d5a93caab4b7f2d3e3e19ee4d9a",
    "95f8a74bf066fa7336034caae6ce5dd8afa2926b572db00019844fc041f24859",
))
STEM_DIGESTS = frozenset((
    "a43e7288df96c003e1a4fbba1f1d829279d8f081ced8c45f024e17a3cf0b4103",
))


def name_hits(text, digests=NAME_DIGESTS, stems=STEM_DIGESTS):
    """Positions (word indexes) of banned words; never returns the matched text."""

    def h(w):
        return hashlib.sha256(w.encode()).hexdigest()

    words = re.findall(r"[a-z]+", text.lower())
    return [n for n, w in enumerate(words) if h(w) in digests or h(w[:6]) in stems]


PERSON = re.compile(r"\bby [A-Z][a-z]+")         # "designed by Surname" style credits


def _strings(obj):
    if isinstance(obj, dict):
        for v in obj.values():
            yield from _strings(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from _strings(v)
    elif isinstance(obj, str):
        yield obj


def test_adv_name_scanner_catches_a_planted_name():
    """Planted names are invented for this test."""
    planted = hashlib.sha256(b"zorblatt").hexdigest()
    stem = hashlib.sha256(b"quibbl").hexdigest()
    text = "objective computed by Zorblatt of Quibblewerk"
    assert name_hits(text, NAME_DIGESTS | {planted}) == [3]
    assert name_hits(text, NAME_DIGESTS, STEM_DIGESTS | {stem}) == [5]
    assert name_hits(text) == [] and PERSON.search(text)
    assert name_hits("isummicron render, ray-traced using optiland") == []


def test_adv_lens_json_has_no_names():
    doc = json.loads(LENS_JSON.read_text())
    hits = [s for s in _strings(doc) if name_hits(s) or PERSON.search(s)]
    assert not hits, hits
    assert doc["citation"] == "ray-traced from the expired US patent 2,500,046, using optiland"


def test_adv_p1_npz_strings_have_no_names():
    if not P1_NPZ.is_file():
        pytest.skip("P1 tensor not built here")
    z = np.load(P1_NPZ, allow_pickle=False)
    hits = [(k, str(z[k])) for k in z.files if z[k].dtype.kind in "US" and (name_hits(str(z[k])) or PERSON.search(str(z[k])))]
    assert not hits, hits
    assert str(z["lens_citation"]) == "ray-traced from the expired US patent 2,500,046, using optiland"


def p3_identity(path):
    """What P3 item 11 compares (ruling 2026-12-07): never the npz bytes, because ``front_build``
    embeds the git sha."""
    with np.load(path, allow_pickle=False) as z:
        sha = {k: hashlib.sha256(np.ascontiguousarray(z[k]).tobytes()).hexdigest()
               for k in ("kernels", "kernels_front")}
        assert str(z["kernels_sha256"]) == sha["kernels"]
        assert str(z["kernels_front_sha256"]) == sha["kernels_front"]
        return (sha["kernels"], sha["kernels_front"],
                tuple(float(v) for v in z["back_diopters"]), str(z["lens_citation"]))


def test_adv_p1_npz_is_reproducible_after_rebase(tmp_path):
    if not P1_NPZ.is_file():
        pytest.skip("P1 tensor not built here")
    want = p3_identity(P1_NPZ)
    assert want[2] == pytest.approx((0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1 / 0.7 - 1 / 20))
    assert want[3] == "ray-traced from the expired US patent 2,500,046, using optiland"
    with np.load(P1_NPZ, allow_pickle=False) as z:
        rebased = {k: z[k] for k in z.files}
    rebased["front_build"] = np.array(str(rebased["front_build"]).replace("git ", "git 0"))
    other = tmp_path / "rebased.npz"
    np.savez_compressed(other, **rebased)
    assert other.read_bytes() != P1_NPZ.read_bytes()
    assert p3_identity(other) == want
