"""Adversarial probes of the s36 progress redesign (RULINGS 2026-12-05), page logic run in JavaScriptCore.

Tests named ``test_F1_*`` are regression guards for findings the Adversarial round raised and the fix round fixed
(F1: an instant or sub-second finish must not become the expected time, and "longer than usual" never says 0 s).
The rest guard edges the unit tests do not cover (strings both ways, the text fence on the new
sentences, time-left monotonicity, learning hygiene).
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[2] / "summicron" / "gui" / "web"
APP = (WEB / "app.js").read_text()
STRINGS = (WEB / "strings.js").read_text()
JSC = Path("/System/Library/Frameworks/JavaScriptCore.framework")
_m = re.search(r"/\* <progress-logic>.*?\*/\n(.*?)/\* </progress-logic> \*/", APP, re.S)
BLOCK = _m.group(1) if _m else ""

NEW_KEYS = ("ST-PH-read", "ST-PH-back", "ST-PH-front", "ST-PH-finish", "S-LEFT", "S-LONGER", "S-FS-COUNTDOWN",
            "S-FS-BG", "S-LOG-STEP", "S-FS-READY", "S-FS-READY-REDUCED")


@pytest.fixture(scope="module")
def js():
    objc = pytest.importorskip("objc")
    if not JSC.exists():
        pytest.skip("JavaScriptCore not available")
    objc.loadBundle("JavaScriptCore", {}, bundle_path=str(JSC))
    JSContext = objc.lookUpClass("JSContext")

    def run(expr: str):
        ctx = JSContext.alloc().init()
        v = ctx.evaluateScript_("var window = {};\n" + STRINGS + "\n" + BLOCK +
                                "\nJSON.stringify((() => { return " + expr + "; })())")
        exc = ctx.exception()
        if exc is not None:
            raise AssertionError(f"JS exception: {exc.toString()}")
        return json.loads(v.toString())
    return run


def _sentence(js, t):
    key = "S-LEFT" if t["id"] == "left" else "S-LONGER"
    return js(f"window.STR[{json.dumps(key)}]").replace("{s}", str(t["n"]))


# ---------------- time left ----------------

def test_time_left_never_increases_as_time_passes(js):
    for exp in (4.2, 9, 46, 60, 137):
        seq = js(f"Array.from({{length: 2000}}, (_, i) => PROG.timeLeft({exp}, i * {exp} / 1999))")
        ns = [t["n"] for t in seq if t["id"] == "left"]
        assert all(b <= a for a, b in zip(ns, ns[1:])), (exp, ns)
        assert min(ns) >= 1


def test_F1_longer_than_usual_never_says_0_s(js):
    """Finding F1 symptom. A learned expected time under 1 s (an instant held export, a cached result) makes the first tick read
    'longer than usual, 0 s'. The 'never 0' rule covers 'left' only; floor(elapsed) gives 0 here."""
    t = js("PROG.timeLeft(0.05, 0.3)")
    assert not (t["id"] == "longer" and t["n"] == 0), _sentence(js, t)


def test_longer_than_usual_number_is_never_below_the_expected_time(js):
    # past the estimate, the number shown is the elapsed time: it must not read smaller than the estimate itself
    t = js("PROG.timeLeft(9, 9.4)")
    assert t["id"] == "longer" and t["n"] >= 9


# ---------------- expected-time learning ----------------

@pytest.mark.parametrize("bad", ["0", "-3", "NaN", "Infinity", "-Infinity", "'12'", "null", "undefined"])
def test_learn_rejects_garbage(js, bad):
    assert js(f"(() => {{ const st = {{preview: 4.2}}; PROG.learn(st, 'preview', {bad}); return PROG.expectedFor(st, 'preview'); }})()") == 4.2


def test_learn_is_per_key_no_leak_across_kinds_or_sizes(js):
    got = js("(() => { const st = {}; PROG.learn(st, PROG.runKey('preview'), 0.2);"
             " return ['full:full', 'full:4096', 'export:full', 'export:2048'].map((k) => PROG.expectedFor(st, k)); })()")
    assert got == [60, 60, 60, 60]


def test_F1_a_sub_second_finish_does_not_become_the_expected_time(js):
    """Finding F1 (wiring, not a prescribed fix): onDone learns runSecs(run) for every finished run. The bridge answers an export from a held result with
    elapsedS 0.0 (bridge.py _finish_instant), so wall time is the bridge round trip (~0.1 s). learn() accepts it, and
    the next real export starts at 92 % and 'longer than usual'. Window probe 'instant' shows it end to end."""
    v = js("(() => { const st = {}; PROG.learn(st, 'export:full', 0.08); return PROG.expectedFor(st, 'export:full'); })()")
    assert v >= 1, f"expected time learned from an instant finish: {v} s"


def test_extreme_elapsed_is_not_learned(js):
    """F4: a run that took 10 h (the machine slept) leaves the previous value or the seed (preview stays 9 s)."""
    t = js("(() => { const st = {}; PROG.learn(st, 'preview', 36000); return PROG.timeLeft(PROG.expectedFor(st, 'preview'), 0); })()")
    assert t == {"id": "left", "n": 9}
    v = js("(() => { const st = {preview: 4.2}; PROG.learn(st, 'preview', 36000); return PROG.expectedFor(st, 'preview'); })()")
    assert v == 4.2


# ---------------- bar ----------------

def test_bar_cap_holds_for_tiny_expected(js):
    assert js("PROG.barFrac(0, 0.01, 0.001)") == pytest.approx(0.92)
    assert js("PROG.barFrac(0, 5, 0)") == 0


# ---------------- phases ----------------

def test_phase_unknown_stage_before_blur_is_read_and_never_negative(js):
    assert js("PROG.phaseName(PROG.nextPhase(-1, 'other'))") == "read"
    assert js("PROG.phaseName(PROG.nextPhase(undefined, 'weird-new-stage'))") == "read"


# ---------------- strings ----------------

def _keys():
    return set(re.findall(r'^\s*"([A-Z][A-Z0-9]*-[A-Za-z0-9-]+)":', STRINGS, re.M))


def test_every_new_key_exists_and_is_used():
    keys = _keys()
    for k in NEW_KEYS:
        assert k in keys, k
        if k.startswith("ST-PH-"):
            assert '"ST-PH-" + PROG.phaseName' in APP and f'"{k[6:]}"' in BLOCK, k
        else:
            assert f'"{k}"' in APP, f"{k} defined but never used"


def test_every_literal_key_used_in_app_exists():
    used = set(re.findall(r'(?:fmt|plain)\("([A-Z][A-Z0-9]*-[A-Za-z0-9-]*[A-Za-z0-9])"(?!\s*\+)', APP)) | \
        set(re.findall(r'STR\["([A-Z][A-Z0-9]*-[A-Za-z0-9-]+)"\]', APP))
    assert used - _keys() == set()


def test_no_old_stage_keys_left():
    assert not re.search(r'"ST-(?!PH-)[a-z]', STRINGS + APP)


def test_new_sentences_pass_the_text_fence():
    keys = dict(re.findall(r'^\s*"([A-Z][A-Z0-9]*-[A-Za-z0-9-]+)":\s*"((?:[^"\\]|\\.)*)"', STRINGS, re.M))
    brand = re.compile("|".join(x[::-1] for x in ("norcimmu", "acieL", "ztieL")), re.I)
    for k in NEW_KEYS:
        s = keys[k]
        assert "--" not in s and ("/Us" + "ers/") not in s and ("/Vol" + "umes/") not in s and not brand.search(s), (k, s)
        assert "step" not in s.lower() or k == "S-LOG-STEP", (k, s)

