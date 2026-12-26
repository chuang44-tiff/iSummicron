"""Adversarial tests of the builder: attack ``--back-diopters`` and the byte-identity gate's three states.

Self-contained: no ``runs/`` file, no other checkout, no optiland. The build script
(``scripts/build_psf/build_raytrace_tensor.py``) imports optiland only through
``_lens_common``; it is loaded here with a stub ``_lens_common`` (monkeypatched into
``sys.modules``) so ``main()`` runs up to the first optiland use and its real argument
wiring, axis derivation, byte-identity gate label and exit rule are exercised, never grepped.

In-tree inputs only: ``scripts/build_psf/_gates.py``, ``summicron/render/_artifacts.py``
(AST-read pins), ``summicron/_artifacts/*.npz`` (far node, d0 and front block are
rebuild-invariant), the committed ``tensors-v3-manifest.json`` and the synthetic tensor
fixture ``tests/fixtures/synthetic_tensor_v2.py`` (read-only import).

Known bugs are ``xfail(strict=True, reason="BUG: ...")``.
"""
from __future__ import annotations

import ast
import hashlib
import importlib.util
import json
import math
import shlex
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
BUILD_DIR = ROOT / "scripts" / "build_psf"
BUILD_PY = BUILD_DIR / "build_raytrace_tensor.py"
MANIFEST = ROOT / "doc" / "plan" / "phase2" / "section37_back-retrace-054" / "tensors-v3-manifest.json"
SHIP = ROOT / "summicron" / "_artifacts"
LENS_FILES = {"35": "psf_lens35_us3006249_fu0.4.npz", "50": "psf_lens50_doublegauss_fu0.4.npz"}

if not (BUILD_DIR / "_gates.py").is_file() or not BUILD_PY.is_file():
    pytest.skip("scripts/build_psf absent (staged release tree)", allow_module_level=True)
if str(BUILD_DIR) not in sys.path:
    sys.path.insert(0, str(BUILD_DIR))
import _gates as g  # noqa: E402


def _need_manifest():
    if not MANIFEST.is_file():
        pytest.skip("doc/plan s37 manifest absent (staged release tree)")

FOCUS, FAR = 0.7, 20.0
CAP_D = 1.0 / 0.7 - 1.0 / 20.0
R1 = "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,cap"
R1_NUM = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2]
FH2 = "0.1,0.2,0.3,0.4,0.6,0.8,1.0,1.2,1.4,1.6,1.8,2.0"


def parse(text, n=10):
    return g.parse_back_diopters(text, FOCUS, FAR, n=n)


def sha32(a):
    return hashlib.sha256(np.ascontiguousarray(a, dtype=np.float32).tobytes()).hexdigest()


def sha_raw(a):
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def ast_pins(name):
    src = (ROOT / "summicron" / "render" / "_artifacts.py").read_text()
    for n in ast.walk(ast.parse(src)):
        if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value is not None:
            tg = n.targets if isinstance(n, ast.Assign) else [n.target]
            if any(isinstance(t, ast.Name) and t.id == name for t in tg):
                return ast.literal_eval(n.value)
    raise AssertionError(f"{name} not found in _artifacts.py")


# --------------------------------------------------------------------------- stub import
class _Sentinel(Exception):
    pass


@pytest.fixture
def brt(monkeypatch):
    """The real build script, imported with a stub ``_lens_common`` (no optiland)."""
    stub = types.ModuleType("_lens_common")
    stub.be = None
    stub.PATENT_JSON = "stub-lens.json"
    stub.load_lens = lambda p: {}          # check_lens_gates({}) passes
    monkeypatch.setitem(sys.modules, "_lens_common", stub)
    monkeypatch.setattr(sys, "path", list(sys.path))   # the script inserts HERE / ROOT
    monkeypatch.setattr(sys, "argv", list(sys.argv))
    spec = importlib.util.spec_from_file_location("_s37_adv_build_raytrace_tensor", str(BUILD_PY))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.gates_mod is g or mod.gates_mod.__file__ == g.__file__
    return mod


def _argv(tmp_path, *extra, schema=2):
    out = tmp_path / "out" / "t.npz"
    base = ["build_raytrace_tensor.py", "--fu", "0.4", "--out", str(out), "--schema", str(schema)]
    if schema == 2:
        base += ["--front-diopters", FH2]
    return base + list(extra), out


def _run_main_until_axes(brt, monkeypatch, argv):
    """Run ``main()`` until ``shipped_axes`` is called; return the ``back_d`` it received."""
    seen = {}

    def spy(back_d=None):
        seen["back_d"] = back_d
        seen["axes"] = brt.__dict__["_real_shipped_axes"](back_d)
        raise _Sentinel()

    brt._real_shipped_axes = brt.shipped_axes
    monkeypatch.setattr(brt, "shipped_axes", spy)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(_Sentinel):
        brt.main()
    return seen


# --------------------------------------------------------------------------- main() wiring
BAD_LISTS = [
    "", " ", "\t", ",", ",,,,,,,,,",
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,cap",                     # 9 tokens (8 nodes + cap)
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2",                     # 9 nodes, no cap
    "0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,1.0,1.2,cap",             # 11 tokens
    "0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,1.0,1.2",                 # 10 numbers, cap missing
    "cap,0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2",                 # cap first
    "0.1,0.2,0.3,0.4,0.5,cap,0.6,0.8,1.0,1.2",                 # cap misplaced
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2, CAP ",
    "0.1;0.2;0.3;0.4;0.5;0.6;0.8;1.0;1.2;cap",                 # wrong separator
    "0.1 0.2 0.3 0.4 0.5 0.6 0.8 1.0 1.2 cap",
    ",0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,cap",                    # leading empty token
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,cap,",                # trailing empty token
    "0.0,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,cap",
    "-0.0,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,cap",
    "1e-400,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,cap",              # underflows to 0.0
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.4285714285714286,cap",  # == 1/0.7 exactly
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.4,cap",                 # between cap and 1/focus
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.3785714285714286,cap",  # == cap exactly
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.2,1.0,cap",                 # decreasing
    "0.1,0.1,0.3,0.4,0.5,0.6,0.8,1.0,1.2,cap",                 # repeated
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,ca p",
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,cap.",
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,20",                  # metres, not the cap token
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,inf",
    "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,nan,cap",
    "0. 1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,cap",                # whitespace inside a token
]


@pytest.mark.parametrize("bad", BAD_LISTS)
def test_main_refuses_bad_list_before_any_output(brt, monkeypatch, tmp_path, bad):
    argv, out = _argv(tmp_path, f"--back-diopters={bad}")
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as e:
        brt.main()
    assert isinstance(e.value.code, str) and e.value.code.startswith("FAIL"), e.value.code
    assert "back-diopters" in e.value.code
    assert not out.parent.exists(), "a refused list must not create the output/cache dirs"


@pytest.mark.parametrize("bad", ["-0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,cap",
                                 "0.1,-0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,cap"])
@pytest.mark.parametrize("form", ["eq", "sep"])
def test_main_refuses_negative_any_argv_form(brt, monkeypatch, tmp_path, bad, form):
    extra = [f"--back-diopters={bad}"] if form == "eq" else ["--back-diopters", bad]
    argv, out = _argv(tmp_path, *extra)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as e:
        brt.main()
    assert e.value.code not in (0, None)      # argparse (2) or the parser (FAIL ...)
    assert not out.parent.exists()


@pytest.mark.parametrize("text", [R1, "", "garbage"])
def test_main_refuses_back_diopters_with_schema_1(brt, monkeypatch, tmp_path, text):
    argv, out = _argv(tmp_path, f"--back-diopters={text}", schema=1)
    monkeypatch.setattr(sys, "argv", argv)
    with pytest.raises(SystemExit) as e:
        brt.main()
    assert "requires --schema 2" in str(e.value.code)
    assert not out.parent.exists()


def test_main_r1_reaches_axes_with_exact_grid(brt, monkeypatch, tmp_path):
    argv, _ = _argv(tmp_path, "--back-diopters", " 0.1, 0.2,0.3 ,0.4,0.5,0.6,0.8,1.0,1.2,\tcap\n")
    seen = _run_main_until_axes(brt, monkeypatch, argv)
    assert seen["back_d"] == R1_NUM + ["cap"]
    _, _, od = seen["axes"]
    exact = [0.7] + [1.0 / (1.0 / 0.7 - d) for d in R1_NUM] + [20.0]
    assert od.dtype == np.float64 and od.tolist() == exact          # bit-exact, cap assigned
    assert od[-1] == 20.0 and np.all(np.diff(od) > 0)


def test_main_default_list_is_untouched(brt, monkeypatch, tmp_path):
    from summicron.psf_model import ray_kernel as rk
    argv, _ = _argv(tmp_path)
    seen = _run_main_until_axes(brt, monkeypatch, argv)
    assert seen["back_d"] is None
    edges, rc, od = seen["axes"]
    assert od.tobytes() == rk.OBJECT_DISTANCES_M.astype(np.float64).tobytes()
    assert edges.tobytes() == rk.RADIAL_EDGES.astype(np.float64).tobytes()


def test_shipped_axes_refuses_wrong_length_even_without_parser(brt):
    with pytest.raises(SystemExit):
        brt.shipped_axes([0.1, 0.2, "cap"])
    with pytest.raises(SystemExit):
        brt.shipped_axes(R1_NUM + [1.3, "cap"])          # 11 nodes
    with pytest.raises(SystemExit):
        brt.shipped_axes(R1_NUM[:-1] + ["CAP", "cap"])   # bad token reaches back_axes


# --------------------------------------------------------------------------- parser extras
def test_parser_output_types_and_whitespace_forms():
    out = parse("\n0.1,\t0.2 ,0.3,0.4,0.5,0.6,0.8,1.0,1.2,cap\r\n")
    assert out == R1_NUM + ["cap"]
    assert all(type(v) is float for v in out[:-1])


def test_parser_n_is_enforced():
    with pytest.raises(SystemExit):
        parse(R1, n=11)
    with pytest.raises(SystemExit):
        parse(R1, n=9)


def test_parser_last_node_one_ulp_below_cap_is_still_behind_far_end():
    v = float(np.nextafter(CAP_D, 0.0))
    out = parse(",".join(map(repr, R1_NUM[:-1] + [v])) + ",cap")
    od = g.back_axes_from_diopters(out, FOCUS, FAR)
    assert od[-1] == 20.0 and od[-2] < 20.0
    # one ulp between 1/focus and the cap is refused (not increasing towards the cap)
    with pytest.raises(SystemExit):
        parse(",".join(map(repr, R1_NUM[:-1] + [float(np.nextafter(CAP_D, 2.0))])) + ",cap")


def test_back_axes_cap_assigned_for_other_focus_and_far():
    out = g.parse_back_diopters("0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.85,cap", 1.0, 10.0)
    od = g.back_axes_from_diopters(out, 1.0, 10.0)
    assert od[0] == 1.0 and od[-1] == 10.0
    assert np.all(np.diff(od) > 0)


def test_planted_wrong_distance_node_is_visible_downstream():
    """A list with one planted node (0.3 -> 0.35) parses, but it is not the v3 grid: the
    cache context refuses a v3 cache and the gate against a v3 pin list stays N/A."""
    good = g.back_axes_from_diopters(parse(R1), FOCUS, FAR)
    bad_list = parse("0.1,0.2,0.35,0.4,0.5,0.6,0.8,1.0,1.2,cap")
    bad = g.back_axes_from_diopters(bad_list, FOCUS, FAR)
    assert np.flatnonzero(good != bad).tolist() == [3]
    ctx_good = g.back_cache_context(good, 24, 1600, "us3006249_ex2")
    assert not g.back_cache_context_ok(ctx_good, g.back_cache_context(bad, 24, 1600, "us3006249_ex2"))
    bd_good = (1.0 / good[0] - 1.0 / good[1:]).tolist()
    bd_bad = (1.0 / bad[0] - 1.0 / bad[1:]).tolist()
    assert g.gb_status(bd_bad, True, bd_good) == "N/A"
    assert g.gb_status(bd_good, True, bd_good) is True


@pytest.mark.parametrize("text", [
    "1e-300,0.2,0.3,0.4,0.5,0.6,0.8,1.0,1.2,cap",
    "0.1,0.2,0.3,0.4,0.5,0.7189434471723587,0.7189434471723588,1.0,1.2,cap",
])
def test_parser_accepts_only_lists_with_increasing_object_distances(text):
    try:
        out = parse(text)
    except SystemExit:
        return                                            # refused at parse time: correct
    od = g.back_axes_from_diopters(out, FOCUS, FAR)
    assert np.all(np.diff(od) > 0), od.tolist()


def test_collapsed_grid_is_at_least_refused_by_assembly_or_validate_v2():
    """The fail-late safety net for the bug above: the builder's meta path refuses it."""
    from summicron.psf_model import ray_kernel as rk
    from tests.fixtures.synthetic_tensor_v2 import (
        FRONT_DIOPTERS, R_DEFAULT, make_back_kernels, make_front_kernels)
    # the parser now refuses this list up front, so build the collapsed grid by hand
    dd = [1e-300, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, "cap"]
    od = np.asarray([FOCUS] + [FAR if v == "cap" else 1.0 / (1.0 / FOCUS - v) for v in dd])
    meta = {"object_distances_m": od, "defocus_ratios": np.linspace(0, 1, 11),
            "back_diopters": np.asarray([1.0 / od[0] - 1.0 / z for z in od[1:]])}
    F = len(FRONT_DIOPTERS)
    with pytest.raises(ValueError):
        t = rk.assemble_tensor(make_back_kernels(), meta)
        t2 = rk.assemble_front_block(
            t, make_front_kernels(), np.asarray(FRONT_DIOPTERS, dtype=np.float64),
            front_transmission=np.full((R_DEFAULT, F), 0.98),
            front_transmission_nominal_disc=np.full((R_DEFAULT, F), 1.0),
            front_pixel_pitch_um=np.full((R_DEFAULT, F), 0.8), front_build=np.array("adv"))
        rk.validate_v2(t2)


def _builder_meta_v3(back_text=R1, od_override=None):
    """The builder's exact meta path (``meta['object_distances_m'] = dists`` and
    ``meta['back_diopters'] = 1/dists[0] - 1/z``), then assemble + front block."""
    from summicron.psf_model import ray_kernel as rk
    from tests.fixtures.synthetic_tensor_v2 import (
        FRONT_DIOPTERS, R_DEFAULT, make_back_kernels, make_front_kernels)
    dists = g.back_axes_from_diopters(parse(back_text), FOCUS, FAR)
    meta = {"object_distances_m": dists if od_override is None else od_override,
            "defocus_ratios": np.linspace(0, 1, 11),
            "back_diopters": np.asarray([1.0 / dists[0] - 1.0 / z for z in dists[1:]])}
    t = rk.assemble_tensor(make_back_kernels(), meta)
    F = len(FRONT_DIOPTERS)
    return rk.assemble_front_block(
        t, make_front_kernels(), np.asarray(FRONT_DIOPTERS, dtype=np.float64),
        front_transmission=np.full((R_DEFAULT, F), 0.98),
        front_transmission_nominal_disc=np.full((R_DEFAULT, F), 1.0),
        front_pixel_pitch_um=np.full((R_DEFAULT, F), 0.8), front_build=np.array("adv"))


def test_builder_meta_path_validates_and_matches_manifest():
    from summicron.psf_model import ray_kernel as rk
    t = _builder_meta_v3()
    rk.validate_v2(t)
    _need_manifest()
    man = json.loads(MANIFEST.read_text())["lenses"]["35"]
    assert np.asarray(t["back_diopters"], dtype=np.float64).tolist() == man["back_diopters"]
    assert np.asarray(t["object_distances_m"], dtype=np.float64).tolist() == man["object_distances_m"]


def test_builder_meta_path_planted_wrong_od_is_refused():
    from summicron.psf_model import ray_kernel as rk
    od = g.back_axes_from_diopters(parse(R1), FOCUS, FAR).copy()
    od[3] = 1.0 / (1.0 / 0.7 - 0.35)                       # planted wrong-distance node
    with pytest.raises(ValueError, match="back_diopters"):
        rk.validate_v2(_builder_meta_v3(od_override=od))


# --------------------------------------------------------------------------- back-block gate tri-state
def test_gb_status_custom_list_is_never_true_without_a_pinned_list():
    r1 = R1_NUM + [CAP_D]
    for sha_ok in (True, False, 1, np.bool_(True)):
        v = g.gb_status(r1, sha_ok, None)
        assert v == "N/A" and v is not True and g.gate_label(v) == "N/A"
    for pin in ([], r1[:-1], [float("nan")] * 10, list(reversed(r1)), [v * (1 + 1e-9) for v in r1]):
        assert g.gb_status(r1, True, pin) == "N/A"
    assert g.gb_status(r1, False, np.asarray(r1)) is False     # matching pinned list: a real FAIL
    assert g.gb_status(r1, np.bool_(True), np.asarray(r1)) is True


def test_gates_pass_rule_with_na():
    assert not g.gates_pass({"G-B": "N/A", "G-B-FAR": False, "G-B-FRONT": True})
    assert not g.gates_pass({"G-B": "N/A", "G-B-FAR": True, "G-B-FRONT": False})
    assert g.gates_pass({"G-B": "N/A", "G-B-FAR": True, "G-B-FRONT": True})
    assert not g.gates_pass({"G-B": "N/A", "G-S": None})


@pytest.mark.parametrize("val", ["FAIL", "n/a", "N/A ", "False", "NA"])
def test_gate_helpers_fail_closed_on_unknown_strings(val):
    assert not g.gates_pass({"G-B": val, "G-S": True})
    assert g.gate_label(val) != "PASS"


def _find_fstring(tree, needle):
    for n in ast.walk(tree):
        if isinstance(n, ast.JoinedStr):
            consts = "".join(v.value for v in n.values if isinstance(v, ast.Constant))
            if needle in consts:
                return n
    raise AssertionError(f"f-string with {needle!r} not found")


def _eval_node(node, ns):
    expr = ast.Expression(body=node)
    ast.fix_missing_locations(expr)
    return eval(compile(expr, "<build-ast>", "eval"), {"__builtins__": __builtins__}, ns)


@pytest.fixture(scope="module")
def build_tree():
    return ast.parse(BUILD_PY.read_text())


@pytest.mark.parametrize("gb,expect,forbid", [
    ("N/A", "-> N/A", ("PASS", "FAIL")),
    (True, "-> PASS", ("FAIL", "N/A")),
    (False, "-> FAIL (STOP", ("PASS", "N/A")),
])
def test_gb_log_line_as_executed(build_tree, gb, expect, forbid):
    node = _find_fstring(build_tree, "G-B back kernels sha256 ")
    line = _eval_node(node, {"gates": {"G-B": gb}, "gates_mod": g, "ksha": "k" * 64,
                             "gb_lens": "35", "gb_sha": "p" * 64})
    assert expect in line, line
    verdict = line.split("->", 1)[1]
    for word in forbid:
        assert word not in verdict, line


@pytest.mark.parametrize("val,label", [(True, "PASS"), (False, "FAIL")])
def test_gb_far_and_front_log_lines_as_executed(build_tree, val, label):
    for needle, key in (("G-B-FAR far node", "G-B-FAR"), ("G-B-FRONT kernels_front_sha256", "G-B-FRONT")):
        line = _eval_node(_find_fstring(build_tree, needle),
                          {"gates": {key: val}, "gates_mod": g, "gb_lens": "50"})
        assert line.rstrip().endswith(label), line


def test_manifest_gates_record_keeps_na_as_string(build_tree):
    comp = None
    for n in ast.walk(build_tree):
        if isinstance(n, ast.keyword) and n.arg == "gates" and isinstance(n.value, ast.DictComp):
            comp = n.value
    assert comp is not None
    rec = _eval_node(comp, {"gates": {"G-B": "N/A", "G-B-FAR": np.bool_(True), "G-S": np.bool_(False)}})
    assert rec == {"G-B": "N/A", "G-B-FAR": True, "G-S": False}
    assert rec["G-B"] is not True and type(rec["G-B-FAR"]) is bool
    json.dumps(rec)                                   # serialisable as written


def test_build_assembles_gb_gates_only_through_the_helper(build_tree):
    """Structural: the build never assigns gates['G-B*'] itself (an earlier false PASS lived in a
    hand-written assignment); the one writer is gates.update(gates_mod.assemble_gb_gates(...))."""
    for n in ast.walk(build_tree):
        if isinstance(n, (ast.Assign, ast.AugAssign, ast.AnnAssign)):
            tg = n.targets if isinstance(n, ast.Assign) else [n.target]
            for t in tg:
                if isinstance(t, ast.Subscript) and ast.unparse(t.value) == "gates":
                    assert not ast.unparse(t.slice).strip("'\"").startswith("G-B"), ast.unparse(n)
    ups = [n for n in ast.walk(build_tree) if isinstance(n, ast.Call)
           and ast.unparse(n.func) == "gates.update" and n.args
           and isinstance(n.args[0], ast.Call)
           and ast.unparse(n.args[0].func) == "gates_mod.assemble_gb_gates"]
    assert len(ups) == 1
    call = ups[0].args[0]
    assert ast.unparse(call.args[1]) == "gb_sha_ok"           # the byte-pin comparison feeds it
    assert ast.unparse(call.args[0]).startswith("None if back_d is None")
    src = ast.unparse(build_tree)
    assert "sys.exit(0 if gates_mod.gates_pass(gates) else 3)" in src
    assert "gb_ok" not in src                                  # the spike's override variable is gone


def _gb(custom, sha_ok=True, pin=None, far=None, d0=None, front=None, lens="35", pins=None):
    far = g.FAR_NODE_SHA256[lens] if far is None else far
    d0 = g.D0_DELTA_SHA256 if d0 is None else d0
    pins = {lens: "f" * 64} if pins is None else pins
    front = pins[lens] if front is None else front
    return g.assemble_gb_gates(custom, sha_ok, pin, far, d0, front, lens, pins)


def test_assemble_gb_gates_behaviour():
    lst = [0.1, 0.2, 0.3]
    r = _gb(lst, sha_ok=True)                       # custom list: N/A even when the sha "matches"
    assert r == {"G-B": "N/A", "G-B-FAR": True, "G-B-FRONT": True}
    assert r["G-B"] is not True and type(r["G-B-FAR"]) is bool and type(r["G-B-FRONT"]) is bool
    assert _gb(lst, sha_ok=False)["G-B"] == "N/A"
    assert _gb(None, sha_ok=True) == {"G-B": True}  # default build: the real byte pin, no extras
    assert _gb(None, sha_ok=False) == {"G-B": False}
    assert _gb(lst, pin=lst, sha_ok=False)["G-B"] is False   # pinned twin: real comparison
    assert _gb(lst, pin=lst, sha_ok=True)["G-B"] is True
    # planted far, d0 and front defects fail their own gate and nothing else
    assert _gb(lst, far="0" * 64) == {"G-B": "N/A", "G-B-FAR": False, "G-B-FRONT": True}
    assert _gb(lst, d0="0" * 64) == {"G-B": "N/A", "G-B-FAR": False, "G-B-FRONT": True}
    assert _gb(lst, front="0" * 64) == {"G-B": "N/A", "G-B-FAR": True, "G-B-FRONT": False}
    assert not g.gates_pass(_gb(lst, far="0" * 64))
    assert g.gates_pass(_gb(lst))


# --------------------------------------------------------------------------- far node / d0 / front
def _delta(k=183, r=12):
    d = np.zeros((r, k, k), dtype=np.float32)
    d[:, k // 2, k // 2] = 1.0
    return d


def test_d0_constant_is_the_strict_183_delta_from_scratch():
    assert sha32(_delta()) == g.D0_DELTA_SHA256


@pytest.fixture
def clean_far(monkeypatch):
    rng = np.random.default_rng(37)
    far = rng.random((12, 183, 183), dtype=np.float32)
    far[:, 0, 0] = 0.0
    d9 = rng.random((12, 183, 183), dtype=np.float32)
    monkeypatch.setitem(g.FAR_NODE_SHA256, "35", sha32(far))
    assert g.gb_far_ok(sha32(far), sha32(_delta()), "35")      # the clean case passes (non-vacuous)
    return far, d9


def _far_defects(far, d9):
    one_ulp = far.copy()
    one_ulp[5, 91, 91] = np.nextafter(one_ulp[5, 91, 91], np.float32(2.0))
    negz = far.copy()
    negz[0, 0, 0] = np.float32(-0.0)
    rolled = np.roll(far, 1, axis=-1)
    rbins = far[::-1].copy()
    flipped = far[:, ::-1, :].copy()
    return {"one_ulp": one_ulp, "neg_zero": negz, "rolled_1px": rolled, "r_bins_reversed": rbins,
            "flipped": flipped, "swapped_with_d9": d9}


@pytest.mark.parametrize("defect", ["one_ulp", "neg_zero", "rolled_1px", "r_bins_reversed",
                                    "flipped", "swapped_with_d9"])
def test_far_gate_planted_defects_fail(clean_far, defect):
    far, d9 = clean_far
    bad = _far_defects(far, d9)[defect]
    assert not g.gb_far_ok(sha32(bad), sha32(_delta()), "35")


def test_far_gate_wrong_lens_and_float64_bytes(clean_far):
    far, _ = clean_far
    assert not g.gb_far_ok(sha32(far), sha32(_delta()), "50")
    # raw float64 bytes never match; the builder hashes after an explicit float32 cast
    assert not g.gb_far_ok(sha_raw(far.astype(np.float64)), sha32(_delta()), "35")


@pytest.mark.parametrize("defect", ["off_centre", "0.999", "denormal", "box_185", "r_11"])
def test_d0_planted_defects_fail(clean_far, defect):
    far, _ = clean_far
    d = _delta()
    if defect == "off_centre":
        d[3] = 0.0
        d[3, 91, 92] = 1.0
    elif defect == "0.999":
        d[7, 91, 91] = np.float32(0.999)
    elif defect == "denormal":
        d[0, 0, 0] = np.float32(1e-45)
    elif defect == "box_185":
        d = _delta(185)
    elif defect == "r_11":
        d = _delta(r=11)
    assert not g.gb_far_ok(sha32(far), sha32(d), "35")


@pytest.mark.parametrize("lens", ["35", "50"])
def test_front_gate_planted_string_defects(lens):
    pins = ast_pins("KERNELS_FRONT_SHA256")
    good = pins[lens]
    other = pins["50" if lens == "35" else "35"]
    assert g.gb_front_ok(good, lens, pins)
    assert g.gb_front_ok(np.array(good), lens, pins)         # the 0-d str main() passes via str()
    for bad in (good[:63], good.upper(), good + "\n", " " + good, other, "", good[:-1] + "0"
                if good[-1] != "0" else good[:-1] + "1"):
        assert not g.gb_front_ok(bad, lens, pins), bad


@pytest.mark.parametrize("lens", ["35", "50"])
def test_real_shipped_far_d0_front_and_planted_fault(lens):
    """Rebuild-invariant bytes in-tree: the far node, the d0 delta and the front block."""
    from summicron.psf_model import ray_kernel as rk
    with np.load(SHIP / LENS_FILES[lens], allow_pickle=False) as z:
        k = np.array(z["kernels"])
        kf = np.array(z["kernels_front"])
    assert g.gb_far_ok(sha32(k[:, -1]), sha32(k[:, 0]), lens)
    assert rk.array_sha256(kf) == ast_pins("KERNELS_FRONT_SHA256")[lens]
    far = k[:, -1].copy()
    far[11, 0, 0] = np.nextafter(far[11, 0, 0], np.float32(1.0))     # a planted 1-ulp tail defect
    assert not g.gb_far_ok(sha32(far), sha32(k[:, 0]), lens)
    assert not g.gb_far_ok(sha32(k[:, -2]), sha32(k[:, 0]), lens)   # d9 standing in for the far node
    kf2 = kf.copy()
    kf2[0, 0, 0, 0] += np.float32(1e-30)
    assert not g.gb_front_ok(rk.array_sha256(kf2), lens, ast_pins("KERNELS_FRONT_SHA256"))


# --------------------------------------------------------------------------- shipped_back_diopters
def _write_npz(p, with_key):
    p.parent.mkdir(parents=True, exist_ok=True)
    extra = {"back_diopters": np.asarray(R1_NUM + [CAP_D])} if with_key else {}
    np.savez(str(p), kernels=np.zeros((1,), dtype=np.float32), **extra)


def _copy_artifacts_py(tmp_path):
    """The pinned lens -> file table is AST-read from ROOT/summicron/render/_artifacts.py."""
    import shutil
    dst = tmp_path / "summicron" / "render"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copy(ROOT / "summicron" / "render" / "_artifacts.py", dst / "_artifacts.py")


def test_shipped_back_diopters_reads_the_key(brt, monkeypatch, tmp_path):
    monkeypatch.setattr(brt, "ROOT", tmp_path)
    _copy_artifacts_py(tmp_path)
    assert brt.shipped_back_diopters("35") is None               # no file
    _write_npz(tmp_path / "summicron" / "_artifacts" / LENS_FILES["35"], with_key=False)
    assert brt.shipped_back_diopters("35") is None
    _write_npz(tmp_path / "summicron" / "_artifacts" / LENS_FILES["35"], with_key=True)
    assert brt.shipped_back_diopters("35") == R1_NUM + [CAP_D]
    assert brt.shipped_back_diopters("50") is None


def test_shipped_back_diopters_uses_the_pinned_target_not_a_glob_decoy(brt, monkeypatch, tmp_path):
    monkeypatch.setattr(brt, "ROOT", tmp_path)
    _copy_artifacts_py(tmp_path)
    _write_npz(tmp_path / "summicron" / "_artifacts" / LENS_FILES["35"], with_key=True)
    _write_npz(tmp_path / "summicron" / "_artifacts" / "psf_lens35_a_backup.npz", with_key=False)
    assert brt.shipped_back_diopters("35") == R1_NUM + [CAP_D]


def test_artifact_pins_ast_read(brt, monkeypatch, tmp_path):
    assert brt.read_artifact_pins("KERNELS_FRONT_SHA256") == ast_pins("KERNELS_FRONT_SHA256")
    with pytest.raises(SystemExit):
        brt.read_artifact_pins("NO_SUCH_PIN_DICT")
    for efl, key in ((35.00000000000001, "35"), (50.000000000000014, "50"), (34.6, "35")):
        assert brt.gb_expected_sha(efl) == (ast_pins("KERNELS_SHA256")[key], key)
    with pytest.raises(SystemExit):
        brt.gb_expected_sha(42.0)


# --------------------------------------------------------------------------- reuse-cache context
def test_cache_context_attacks():
    od = g.back_axes_from_diopters(parse(R1), FOCUS, FAR)
    cur = g.back_cache_context(od, 24, 1600, "us3006249_ex2")
    rt = json.loads(json.dumps(cur))
    assert g.back_cache_context_ok(rt, cur)                     # survives the JSON round trip
    od_eps = od.copy()
    od_eps[5] *= 1 + 1e-11
    nan_od = od.copy()
    nan_od[2] = np.nan
    bad = [
        g.back_cache_context(od_eps, 24, 1600, "us3006249_ex2"),
        g.back_cache_context(nan_od, 24, 1600, "us3006249_ex2"),
        {**rt, "extra": 1},
        {k: v for k, v in rt.items() if k != "lens"},
        {**rt, "seed": "24"},
        {**rt, "grid": 1600.5},
        {**rt, "lens": "US3006249_EX2"},
        {**rt, "object_distances_m": rt["object_distances_m"][::-1]},
        [rt], "context",
    ]
    for stored in bad:
        assert not g.back_cache_context_ok(stored, cur), stored
    # a NaN in both is still refused (fail closed)
    nan_cur = g.back_cache_context(nan_od, 24, 1600, "us3006249_ex2")
    assert not g.back_cache_context_ok(json.loads(json.dumps(nan_cur)), nan_cur)


def test_reuse_cache_refuses_flat_pre_s37_stats(build_tree):
    src = ast.unparse(build_tree)
    assert "'context' not in raw" in src and "'nodes' not in raw" in src
    assert "gates_mod.back_cache_context_ok(raw['context'], back_ctx)" in src
    assert "raw['nodes'].items()" in src


# --------------------------------------------------------------------------- committed manifest
@pytest.fixture(scope="module")
def manifest():
    _need_manifest()
    return json.loads(MANIFEST.read_text())


def _strings(o):
    if isinstance(o, str):
        yield o
    elif isinstance(o, dict):
        for k, v in o.items():
            yield str(k)
            yield from _strings(v)
    elif isinstance(o, list):
        for v in o:
            yield from _strings(v)


def test_manifest_has_no_absolute_or_private_paths(manifest):
    raw = MANIFEST.read_text()
    # needles are assembled from pieces so this file never matches the leak scanners itself
    for bad in ("/Vol" + "umes", "/Us" + "ers", "/priv" + "ate", "/tm" + "p/", "/ho" + "me/", "~/",
                "iSummicron-" + "s37", "82" + "86", "\\" * 2, "sm" + "b:", "af" + "p:"):
        assert bad not in raw, bad
    for s in _strings(manifest):
        for tok in shlex.split(s) if "cd ." in s else [s]:
            assert not tok.startswith("/"), tok


@pytest.mark.parametrize("lens", ["35", "50"])
def test_manifest_grid_is_exactly_the_parsed_r1_list(manifest, lens):
    e = manifest["lenses"][lens]
    od = g.back_axes_from_diopters(parse(R1), FOCUS, FAR)
    assert e["object_distances_m"] == od.tolist()                     # bit-exact
    assert e["back_diopters"] == (1.0 / od[0] - 1.0 / od[1:]).tolist()
    assert e["back_diopters_with_focus"] == [0.0] + e["back_diopters"]
    assert e["back_diopters"][-1] == CAP_D and e["object_distances_m"][-1] == 20.0
    assert e["defocus_ratios"] == np.linspace(0, 1, 11).tolist()
    sd = np.asarray(e["signed_diopters"], dtype=np.float64)
    assert e["focus_index"] == 10 and sd[10] == 0.0
    assert np.allclose(sd[:10], -np.asarray(e["back_diopters"])[::-1], rtol=0, atol=1e-12)
    assert np.allclose(sd[11:], e["front_diopters"], rtol=0, atol=1e-12)
    assert e["back_box"] == 183


@pytest.mark.parametrize("lens", ["35", "50"])
def test_manifest_command_reproduces_the_grid(manifest, lens):
    cmd = manifest["lenses"][lens]["command"]
    toks = shlex.split(cmd)
    i = toks.index("--back-diopters")
    assert toks[i + 1] == R1
    od = g.back_axes_from_diopters(parse(toks[i + 1]), FOCUS, FAR)
    assert od.tolist() == manifest["lenses"][lens]["object_distances_m"]
    assert toks[toks.index("--front-diopters") + 1] == FH2
    assert toks[toks.index("--schema") + 1] == "2"
    assert toks[toks.index("--seed") + 1] == "24"
    assert toks[toks.index("--rays-grid") + 1] == "1600"
    assert "--self-test-front" in toks and "--reuse-cache" not in toks
    out = toks[toks.index("--out") + 1].rstrip(")")      # the command is a "( ... ) > log" subshell
    assert not out.startswith("/") and out.endswith(LENS_FILES[lens])


@pytest.mark.parametrize("lens", ["35", "50"])
def test_manifest_gate_record_relabel(manifest, lens):
    e = manifest["lenses"][lens]
    gates = e["gates"]
    assert gates["G-B"] == "N/A" and gates["G-B"] is not True
    assert g.gate_label(gates["G-B"]) == "N/A"
    assert all(v is True for k, v in gates.items() if k != "G-B"), gates
    assert "PASS" not in json.dumps(gates)
    note = e["gate_record_note"]
    assert "N/A" in note and "G-B-FAR" in note and "G-B-FRONT" in note
    # the far / d0 / front shas recorded are the gate constants and the AST-read pins
    assert e["far_node_sha256"] == g.FAR_NODE_SHA256[lens]
    assert e["d0_delta_sha256"] == g.D0_DELTA_SHA256
    assert e["kernels_front_sha256"] == ast_pins("KERNELS_FRONT_SHA256")[lens]
    assert e["kernels_front_equals_053"] is True
    # a custom (v3) list stays N/A against a file that stores no back_diopters
    assert g.gb_status(e["back_diopters"], True, None) == "N/A"
    assert g.gb_status(e["back_diopters"], True, e["back_diopters"]) is True
    # the gate summary line is N/A, never PASS, and the logs are repo-relative
    gb_lines = [s for s in e["gate_summary_lines"] if s.startswith("G-B ")]
    assert len(gb_lines) == 1 and "-> N/A" in gb_lines[0] and "PASS" not in gb_lines[0]
    assert not e["gate_log"].startswith("/") and e["gate_log"].startswith("runs/s37/")
    assert not e["lens_json"].startswith("/")
    assert math.isclose(e["fu"], 0.4) and e["seed"] == 24 and e["rays_grid"] == 1600


def test_manifest_lens_set_is_exact(manifest):
    assert set(manifest["lenses"]) == {"35", "50"}
    assert manifest["lenses"]["35"]["file"] == LENS_FILES["35"]
    assert manifest["lenses"]["50"]["file"] == LENS_FILES["50"]
    assert manifest["lenses"]["35"]["front_box"] == 251 and manifest["lenses"]["50"]["front_box"] == 243
