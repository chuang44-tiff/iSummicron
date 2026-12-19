"""s38: lens identity in the PSF builder (``--lens-key`` / ``--first-build``) and the s38
transition ceilings rule. The build script is imported with a stub ``_lens_common`` (no optiland).
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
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


@pytest.fixture
def brt(monkeypatch):
    stub = types.ModuleType("_lens_common")
    stub.be = None
    stub.PATENT_JSON = "stub-lens35.json"
    stub.HALF_FIELD_DEG = 14.2775
    stub.load_lens = lambda p: (json.loads(Path(p).read_text()) if Path(p).is_file() else {})
    monkeypatch.setitem(sys.modules, "_lens_common", stub)
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("_s38_build_raytrace_tensor", str(BUILD_PY))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _real_pins = mod.read_artifact_pins
    # P1 state: the builder sees the registry without the (since P3) shipped petzval35 entry
    mod.read_artifact_pins = lambda name: {k: v for k, v in _real_pins(name).items() if k != "petzval35"}
    return mod


class _Reached(Exception):
    pass


def run_main(brt, monkeypatch, tmp_path, *extra):
    """Run ``main()`` up to ``shipped_axes`` (past every argument check, before any trace)."""
    out = tmp_path / "out" / "t.npz"
    argv = ["b", "--fu", "0.4", "--out", str(out), "--schema", "2", "--front-diopters", FRONT, *extra]
    monkeypatch.setattr(sys, "argv", argv)
    seen = {}
    real_parse = brt.argparse.ArgumentParser.parse_args

    def parse(self, *a, **k):
        seen["args"] = real_parse(self, *a, **k)
        return seen["args"]

    def stop(back_d=None):
        raise _Reached()

    monkeypatch.setattr(brt.argparse.ArgumentParser, "parse_args", parse)
    monkeypatch.setattr(brt, "shipped_axes", stop)
    with pytest.raises(_Reached):
        brt.main()
    return seen["args"]


def refused(brt, monkeypatch, tmp_path, *extra) -> str:
    with pytest.raises(SystemExit) as e:
        run_main(brt, monkeypatch, tmp_path, *extra)
    assert not (tmp_path / "out").exists()          # refused before anything is written
    return str(e.value)


# --------------------------------------------------------------------------- lens JSON (item 1)
def test_lens_json_identity_citation_and_stop():
    lens = json.loads(LENS_JSON.read_text())
    assert lens["lens_id"] == "petzval35"
    assert lens["citation"] == "ray-traced from the expired US patent 2,500,046, using optiland"
    assert lens["gs_reference"] == "scan" and lens["stop_assumed"] is True
    i = next(k for k, s in enumerate(lens["surfaces"]) if s.get("stop"))
    assert lens["surfaces"][i - 1]["thickness"] == 18.9
    assert lens["surfaces"][i - 1]["thickness"] + lens["surfaces"][i]["thickness"] == pytest.approx(49.3)


# --------------------------------------------------------------------------- G-B tri-state (item 3)
def delta_block(box=183, r=12):
    d = np.zeros((r, box, box), dtype=np.float32)
    d[:, box // 2, box // 2] = 1.0
    return d


def first_build_gates(block, custom=BACK_LIST):
    return g.assemble_gb_gates(custom, True, None, "a" * 64, "0" * 64, "b" * 64, "petzval35", FP,
                               first_build=True, kernels_pins=KP, d0_block=block)


@pytest.mark.parametrize("custom", [None, BACK_LIST])
@pytest.mark.parametrize("box", [183, 201, 255, 45])
def test_first_build_is_na_with_a_live_d0_gate_at_any_box(custom, box):
    r = first_build_gates(delta_block(box), custom)
    assert r == {"G-B": "N/A", "G-B-FAR": "N/A", "G-B-FRONT": "N/A", "G-B-D0": True}
    assert g.gates_pass(r)


@pytest.mark.parametrize("box", [183, 201])
def test_d0_gate_fails_on_anything_but_the_centred_delta(box):
    c = box // 2
    shifted = np.roll(delta_block(box), 1, axis=2)
    leaked = delta_block(box)
    leaked[7, c, c], leaked[7, c, c + 1] = 0.999, 0.001
    one_bin_empty = delta_block(box)
    one_bin_empty[11] = 0.0
    even = np.zeros((12, box + 1, box + 1), dtype=np.float32)
    even[:, c, c] = 1.0
    for bad in (shifted, leaked, one_bin_empty, even, delta_block(box, r=11),
                delta_block(box).astype(np.float64), delta_block(box)[0], None):
        r = first_build_gates(bad)
        assert r["G-B-D0"] is False and not g.gates_pass(r)


@pytest.mark.parametrize("key", ["35", "50"])
def test_first_build_refused_for_shipped_keys(key):
    for table_pins in (FP, {}):                      # even with an emptied pin table
        with pytest.raises(SystemExit, match="first-build refused"):
            g.assemble_gb_gates(BACK_LIST, True, None, "a" * 64, g.D0_DELTA_SHA256, "b" * 64,
                                key, table_pins, first_build=True, kernels_pins={},
                                d0_block=delta_block())
    with pytest.raises(SystemExit, match="first-build refused"):
        g.check_lens_identity(key, key, True, 2, True, {}, {})


@pytest.mark.parametrize("table", ["kernels", "front", "far"])
def test_first_build_refused_once_any_table_holds_the_key(monkeypatch, table):
    kp = {"petzval35": "x"} if table == "kernels" else {}
    fp = {"petzval35": "x"} if table == "front" else {}
    if table == "far":
        monkeypatch.setitem(g.FAR_NODE_SHA256, "petzval35", "x")
    with pytest.raises(SystemExit, match="already pinned"):
        g.check_lens_identity("petzval35", "petzval35", True, 2, True, kp, fp)


def test_assemble_refuses_first_build_for_a_back_pinned_key():
    with pytest.raises(SystemExit, match="first-build refused"):
        g.assemble_gb_gates(BACK_LIST, True, None, "a" * 64, g.D0_DELTA_SHA256, "b" * 64,
                            "petzval35", FP, first_build=True, kernels_pins={"petzval35": "x"})


def test_unpinned_key_without_first_build_is_a_stop_never_na():
    with pytest.raises(SystemExit, match="--first-build"):
        g.check_lens_identity("petzval35", "petzval35", False, 2, True, KP, FP)
    with pytest.raises(SystemExit, match="G-B STOP"):
        g.assemble_gb_gates(BACK_LIST, True, None, "a" * 64, g.D0_DELTA_SHA256, "b" * 64,
                            "petzval35", FP)


@pytest.mark.parametrize("key", ["35", "50"])
def test_shipped_key_with_a_missing_pin_hard_fails(key):
    g.check_lens_identity(key, key, False, 2, True, KP, FP)      # the real tables are complete
    for kp, fp in (({}, FP), (KP, {})):
        with pytest.raises(SystemExit, match="G-B STOP"):
            g.check_lens_identity(key, key, False, 2, True, kp, fp)


def test_pinned_new_lens_gives_real_verdicts(monkeypatch):
    """P3 shape: once the pins exist the same key gives real PASS/FAIL, no --first-build."""
    monkeypatch.setitem(g.FAR_NODE_SHA256, "petzval35", "a" * 64)
    fp = {**FP, "petzval35": "b" * 64}
    good = g.assemble_gb_gates(BACK_LIST, True, BACK_LIST, "a" * 64, g.D0_DELTA_SHA256, "b" * 64,
                               "petzval35", fp)
    assert good == {"G-B": True, "G-B-FAR": True, "G-B-FRONT": True}
    bad = g.assemble_gb_gates(BACK_LIST, False, BACK_LIST, "c" * 64, g.D0_DELTA_SHA256, "c" * 64,
                              "petzval35", fp)
    assert bad == {"G-B": False, "G-B-FAR": False, "G-B-FRONT": False}


# --------------------------------------------------------------------------- no key = today
@pytest.mark.parametrize("efl,key", [(35.0, "35"), (34.99, "35"), (50.0, "50")])
def test_no_key_resolves_by_efl(brt, efl, key):
    assert brt.gb_expected_sha(efl) == (KP[key], key)


def test_key_resolves_by_identity_not_efl(brt):
    assert brt.gb_expected_sha(35.0, "50") == (KP["50"], "50")
    with pytest.raises(SystemExit, match="G-B STOP"):
        brt.gb_expected_sha(35.0, "petzval35")


def test_no_key_argument_defaults_unchanged(brt, monkeypatch, tmp_path):
    a = run_main(brt, monkeypatch, tmp_path)
    assert (a.patent_lens, a.lens, a.lens_key) == ("stub-lens35.json", "stub-lens35.json", None)
    a = run_main(brt, monkeypatch, tmp_path, "--lens", "other.json")
    assert (a.patent_lens, a.lens) == ("stub-lens35.json", "other.json")
    a = run_main(brt, monkeypatch, tmp_path, "--patent-lens", "p.json")
    assert (a.patent_lens, a.lens) == ("p.json", "p.json")


# --------------------------------------------------------------------------- main() wiring (item 2)
def test_key_makes_patent_lens_follow_lens(brt, monkeypatch, tmp_path):
    a = run_main(brt, monkeypatch, tmp_path, "--lens", str(LENS_JSON),
                 "--lens-key", "petzval35", "--first-build")
    assert a.patent_lens == a.lens == str(LENS_JSON)


def test_key_refuses_a_different_patent_lens(brt, monkeypatch, tmp_path):
    msg = refused(brt, monkeypatch, tmp_path, "--lens", str(LENS_JSON), "--lens-key", "petzval35",
                  "--first-build", "--patent-lens", str(BUILD_DIR / "lenses" / "us3006249_ex2.json"))
    assert "--patent-lens" in msg


@pytest.mark.parametrize("key", ["35", "50", "petzval50"])
def test_key_must_match_the_json_lens_id(brt, monkeypatch, tmp_path, key):
    msg = refused(brt, monkeypatch, tmp_path, "--lens", str(LENS_JSON), "--lens-key", key)
    assert "lens_id" in msg


@pytest.mark.parametrize("key", ["35", "50"])
def test_main_refuses_first_build_for_shipped_keys(brt, monkeypatch, tmp_path, key):
    lj = tmp_path / "l.json"
    lj.write_text(json.dumps({"lens_id": key}))
    msg = refused(brt, monkeypatch, tmp_path, "--lens", str(lj), "--lens-key", key, "--first-build")
    assert "first-build refused" in msg


@pytest.mark.parametrize("env", [31.7, 14.28, 14.0])
def test_half_field_env_must_match_the_json(brt, monkeypatch, tmp_path, env):
    brt.lc.HALF_FIELD_DEG = env
    msg = refused(brt, monkeypatch, tmp_path, "--lens", str(LENS_JSON), "--lens-key", "petzval35",
                  "--first-build")
    assert "half_field_deg" in msg


@pytest.mark.parametrize("hf", [None, "14.2775"])
def test_half_field_missing_or_non_numeric_is_a_fail(brt, monkeypatch, tmp_path, hf):
    lj = tmp_path / "l.json"
    lj.write_text(json.dumps({"lens_id": "petzval35", "half_field_deg": hf}))
    assert "half_field_deg" in refused(brt, monkeypatch, tmp_path, "--lens", str(lj),
                                       "--lens-key", "petzval35", "--first-build")


def test_shipped_lens_jsons_declare_their_build_half_field():
    for name, hf in (("us3006249_ex2.json", 31.7), ("optiland_doublegauss_50f2.json", 23.3962047)):
        assert json.loads((BUILD_DIR / "lenses" / name).read_text())["half_field_deg"] == hf


def test_first_build_needs_a_key(brt, monkeypatch, tmp_path):
    assert "--lens-key" in refused(brt, monkeypatch, tmp_path, "--first-build")


# --------------------------------------------------------------------------- ceilings (item 5)
@pytest.fixture
def probe(monkeypatch):
    if not (ROOT / "scripts" / "s37" / "_s37common.py").is_file() or \
            not (ROOT / "scripts" / "s35" / "_s35common.py").is_file():
        pytest.skip("scripts/s37 or scripts/s35 absent (release tree)")
    monkeypatch.setattr(sys, "path", list(sys.path))
    spec = importlib.util.spec_from_file_location("_s38_probe", str(S38_DIR / "probe_transition.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


RULED = {
    "ramp": {"tent_ratio_min": 0.8, "tent_ratio_max": 1.25, "plateau_back_max": 0.74,
             "plateau_back_fixed_max": 0.9, "nonmono_count_back_w07_max": 0,
             "largest_rise_back_w07_max": 0.03, "box_bias_probe_2048_max": 0.05,
             "box_bias_probe_2856_max": 0.05, "seam_synth_worst_max": 1e-05},
    "backramp": {"nonmono_count_back_w07_max": 0, "largest_rise_back_w07_max": 0.03,
                 "plateau_back_max": 0.99},
    "kitchen": {"g12_a_min": 1.0, "g12_ratio_vs_legacy_min": 0.95},
}


def passing_rec():
    """A record that sits exactly on every ruled ceiling (passes), all gated scenes measured."""
    return {"scenes": {f"{b}_lpetzval35": {"metrics": {k[:-4]: v for k, v in ceil.items()}}
                       for b, ceil in RULED.items()}}


def approved_doc(probe):
    return json.loads(probe.CEILINGS.read_text())


def test_ceilings_file_holds_the_ruled_values(probe):
    doc = approved_doc(probe)
    assert probe.ceilings_status(doc) == "APPROVED"
    assert {b: probe.lens_ceilings(doc, b) for b in doc["ceilings"]} == RULED
    assert "RULINGS.md" in doc["basis"] and "0.99 for Petzval" in doc["basis"]


def test_rows_other_than_plateau_back_equal_the_s37_values(probe):
    s37 = ROOT / "doc/plan/phase2/section37_back-retrace-054/transition-ceilings.json"
    if not s37.is_file():
        pytest.skip("s37 ceilings absent")
    shared = json.loads(s37.read_text())["ceilings"]
    for base, ceil in RULED.items():
        want = {**shared[base].get("*", {}), **shared[base].get("35", {})}
        own = ("plateau_back_max",)
        assert {k: v for k, v in ceil.items() if k not in own} == \
               {k: v for k, v in want.items() if k not in own}


def test_approved_passes_and_each_ceiling_bites(probe):
    doc = approved_doc(probe)
    assert probe.judge(passing_rec(), doc)[1] == []
    for base, ceil in RULED.items():
        for key, lim in ceil.items():
            rec = passing_rec()
            rec["scenes"][f"{base}_lpetzval35"]["metrics"][key[:-4]] = lim + (1 if key.endswith("_max") else -1)
            assert probe.judge(rec, doc)[1], (base, key)


@pytest.mark.parametrize("base,keys", [
    ("ramp", ("tent_ratio_min",)), ("ramp", ("tent_ratio_max",)),
    ("ramp", ("box_bias_probe_2048_max",)), ("ramp", ("box_bias_probe_2856_max",)),
    ("backramp", ("nonmono_count_back_w07_max", "largest_rise_back_w07_max")),
    ("backramp", ("plateau_back_max",))])
def test_approved_fails_when_a_required_role_is_missing(probe, base, keys):
    doc = approved_doc(probe)
    for k in keys:
        del doc["ceilings"][base]["petzval35"][k]
    failed = probe.judge(passing_rec(), doc)[1]
    assert any("missing-role" in f for f in failed), failed
    doc["status"] = "report-only"
    assert probe.judge(passing_rec(), doc)[1] == []


def test_approved_fails_when_a_gated_scene_is_not_measured_or_has_no_ceilings(probe):
    doc = approved_doc(probe)
    rec = passing_rec()
    del rec["scenes"]["backramp_lpetzval35"]
    assert "backramp:not-measured" in probe.judge(rec, doc)[1]
    del doc["ceilings"]["kitchen"]
    assert "kitchen_lpetzval35:no-ceilings" in probe.judge(passing_rec(), doc)[1]


def test_binding_to_tensor_and_tree(probe, monkeypatch):
    doc = approved_doc(probe)
    ap = doc["approved_against"]
    ident = {k: ap[k] for k in probe.IDENTITY_KEYS} | {"tensor_md5": "0" * 32}
    monkeypatch.setattr(probe, "tree_has", lambda sha: sha == ap["tree_sha"])
    assert probe.binding_problems(doc, ident, NEW_SW) == []          # another md5 is not a miss
    assert probe.binding_problems(doc, ident, LEGACY_SW) == []       # switches passed explicitly
    for key in probe.IDENTITY_KEYS:
        assert probe.binding_problems(doc, {**ident, key: "0" * 64}, NEW_SW)
    assert probe.binding_problems(doc, ident, {})                     # tree without the switches
    monkeypatch.setattr(probe, "tree_has", lambda sha: False)
    assert any("history" in p for p in probe.binding_problems(doc, ident, NEW_SW))
    for drop in ("approved_against", "basis"):
        assert probe.binding_problems({k: v for k, v in doc.items() if k != drop}, ident, NEW_SW)
    assert probe.binding_problems({**doc, "status": "report-only"}, {}, {}) == []


def test_tensor_identity_is_computed_from_the_kernels(probe, tmp_path):
    k, kf = np.arange(8, dtype=np.float32), np.arange(5, dtype=np.float32)
    p = tmp_path / "t.npz"
    np.savez(p, kernels=k, kernels_front=kf, kernels_sha256=np.array("lies"))
    got = probe.tensor_identity(p)
    assert got["kernels_sha256"] == hashlib.sha256(k.tobytes()).hexdigest()
    assert got["kernels_front_sha256"] == hashlib.sha256(kf.tobytes()).hexdigest()


@pytest.mark.parametrize("doc", [
    {"ceilings": {"ramp": {"*": {"tent_ratio_max": 9}}}},
    {"ceilings": {"ramp": {"petzval35": {}}, "backramp": {"*": {}}}},
    {"default": {"tent_ratio_max": 9}, "ceilings": {}},
])
def test_star_and_default_are_refused(probe, doc):
    with pytest.raises(probe.C.HardFailure, match="refused"):
        probe.lens_ceilings(doc, "ramp")


def test_the_s37_ceilings_file_is_refused(probe):
    s37 = ROOT / "doc/plan/phase2/section37_back-retrace-054/transition-ceilings.json"
    if not s37.is_file():
        pytest.skip("s37 ceilings absent")
    with pytest.raises(probe.C.HardFailure, match="refused"):
        probe.lens_ceilings(json.loads(s37.read_text()), "ramp")


def test_judge_gates_only_when_approved(probe):
    rec = {"scenes": {"ramp_lpetzval35": {"metrics": {"tent_ratio": 2.0}}}}
    ceil = {"ramp": {"petzval35": {"tent_ratio_max": 1.0}}}
    assert probe.judge(rec, {"status": "report-only", "ceilings": ceil})[1] == []
    assert "ramp_lpetzval35:tent_ratio" in probe.judge(rec, {"status": "APPROVED", "ceilings": ceil})[1]
    assert "zero-rows-checked" in probe.judge(rec, {"status": "APPROVED", "ceilings": {}})[1]


@pytest.mark.parametrize("key", ["petzval35", "35", "50", "a", "mm_85"])
def test_good_keys_are_accepted(key):
    g.check_lens_key(key, KP, FP)


@pytest.mark.parametrize("key", ["_a", "a-b", "a.b", "a b", "ab\n", "Ab", "3_5", "0_50", None, 35])
def test_bad_keys_are_refused(key):
    with pytest.raises(SystemExit, match="invalid --lens-key"):
        g.check_lens_key(key, KP, FP)


def with_third_pin(brt, monkeypatch, table, key="thirdlens"):
    """The builder's AST reader returns the real tables, plus ``key`` in ``table``."""
    real = brt.read_artifact_pins
    monkeypatch.setattr(brt, "read_artifact_pins",
                        lambda name: {**real(name), key: "x" * 64} if name == table else real(name))


@pytest.mark.parametrize("table", ["LENS_ARTIFACTS", "KERNELS_SHA256", "KERNELS_FRONT_SHA256"])
def test_a_third_pinned_lens_is_shipped_with_no_code_change(brt, monkeypatch, tmp_path, table):
    lj = tmp_path / "l.json"
    lj.write_text(json.dumps({"lens_id": "thirdlens", "half_field_deg": 14.2775}))
    args = ("--lens", str(lj), "--lens-key", "thirdlens")
    run_main(brt, monkeypatch, tmp_path / "unpinned", *args, "--first-build")   # still new
    with_third_pin(brt, monkeypatch, table)
    assert "first-build refused" in refused(brt, monkeypatch, tmp_path, *args, "--first-build")
    assert "G-B STOP" in refused(brt, monkeypatch, tmp_path, *args)       # other pins missing


def test_third_pinned_lens_in_the_gate_helpers():
    art = {"35": "a", "50": "b", "thirdlens": "c"}
    with pytest.raises(SystemExit, match="LENS_ARTIFACTS"):
        g.check_lens_identity("thirdlens", "thirdlens", True, 2, True, KP, FP, art)
    with pytest.raises(SystemExit, match="first-build refused"):
        g.assemble_gb_gates(BACK_LIST, False, None, "a" * 64, "0" * 64, "b" * 64, "thirdlens", FP,
                            first_build=True, kernels_pins=KP, d0_block=delta_block(),
                            lens_artifacts=art)
    assert not hasattr(g, "SHIPPED_LENS_KEYS")


@pytest.mark.parametrize("v,head", [(True, "PASS"), ("N/A", "N/A (s37"), (False, "FAIL (STOP"),
                                    ("n/a", "FAIL (STOP"), (1, "FAIL (STOP")])
def test_gb_verdict_text(v, head):
    assert g.gb_verdict_text(v).startswith(head)


LEGACY_SW = {"back_blend": "legacy", "box_parity": "legacy"}
NEW_SW = {"back_blend": "tent", "box_parity": "odd"}


@pytest.mark.parametrize("defaults,switches", [
    (LEGACY_SW, "new"), ({**NEW_SW, "box_parity": "legacy"}, "new"),
    ({**NEW_SW, "back_blend": "legacy"}, "new"), (NEW_SW, "default"), ({}, "default")])
def test_probe_passes_tent_odd_while_a_default_is_legacy(probe, defaults, switches):
    assert probe.choose_switches(defaults) == switches
    note = probe.blend_note(switches, defaults)
    if defaults:
        assert "back_blend=tent" in note and "box_parity=odd" in note and "NOT comparable" not in note
    else:
        assert "LEGACY" in note
    if defaults == LEGACY_SW:                       # an old no-switch record is labelled as such
        assert "NOT comparable" in probe.blend_note("default", defaults)


def test_probe_reads_this_trees_defaults_and_passes_them(probe, monkeypatch):
    from summicron.render.api import RenderOptions

    defaults = probe.tree_defaults()
    assert defaults == {n: getattr(RenderOptions, n) for n in defaults}
    values = probe.C.switch_values(probe.choose_switches(defaults))
    assert values in (("tent", "odd"), (None, None))
    if values == (None, None) and defaults:
        assert defaults == NEW_SW


def test_stop_sweep_variant_keeps_the_air_space(probe):
    spec = importlib.util.spec_from_file_location("_s38_sweep", str(S38_DIR / "stop_sweep.py"))
    sweep = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sweep)
    lens = json.loads(LENS_JSON.read_text())
    for stop in sweep.STOPS:
        s = sweep.variant(lens, stop)["surfaces"]
        assert s[2]["thickness"] == stop and s[2]["thickness"] + s[3]["thickness"] == pytest.approx(49.3)
    assert sweep.variant(lens, 18.9)["surfaces"] == lens["surfaces"]
    r = np.arange(-20, 21)
    disc = ((r[:, None] ** 2 + r[None, :] ** 2) <= 100).astype(float)
    assert sweep.shape(disc)[0] < 1e-6
