"""s36 progress redesign (RULINGS 2026-12-05): the page's pure progress logic.

The logic lives in one marker-delimited block of ``web/app.js`` (``<progress-logic>``) with no DOM and no
strings. These tests slice that block out and run it in JavaScriptCore through pyobjc (macOS only; skipped
where pyobjc or the framework is missing). The sentences are read from ``web/strings.js`` the same way.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[2] / "summicron" / "gui" / "web"
APP = (WEB / "app.js").read_text()
STRINGS = (WEB / "strings.js").read_text()
JSC = Path("/System/Library/Frameworks/JavaScriptCore.framework")

_m = re.search(r"/\* <progress-logic>.*?\*/\n(.*?)/\* </progress-logic> \*/", APP, re.S)
BLOCK = _m.group(1) if _m else ""


@pytest.fixture(scope="module")
def js():
    objc = pytest.importorskip("objc")
    if not JSC.exists():
        pytest.skip("JavaScriptCore not available")
    objc.loadBundle("JavaScriptCore", {}, bundle_path=str(JSC))
    JSContext = objc.lookUpClass("JSContext")

    def run(expr: str):
        ctx = JSContext.alloc().init()  # a fresh context each time: the block declares top-level consts
        src = "var window = {};\n" + STRINGS + "\n" + BLOCK + "\nJSON.stringify((() => { return " + expr + "; })())"
        v = ctx.evaluateScript_(src)
        exc = ctx.exception()
        if exc is not None:
            ctx.setException_(None)
            raise AssertionError(f"JS exception: {exc.toString()}")
        return json.loads(v.toString())
    return run


def test_block_is_pure():
    assert BLOCK, "the <progress-logic> block is missing from app.js"
    for bad in (r"\bdocument\b", r"\bwindow\b", r"\bSTR\b", r"\$\(", r"\bS\.", r"\bperformance\b", r"\bnow\(\)"):
        assert not re.search(bad, BLOCK), bad


# ---- 2. phase words ----

@pytest.mark.parametrize("stage,step,steps,want", [
    ("read-photo", None, None, "read"), ("read-depth", None, None, "read"), ("load-lens", None, None, "read"),
    ("prepare", None, None, "read"), ("other", None, None, "read"),
    ("blur", 1, 11, "back"), ("blur", 10, 11, "back"), ("blur", 11, 11, "front"),
    ("blur", None, None, "back"), ("blur", 0, 0, "back"),
    ("finish", None, None, "finish"), ("save", None, None, "finish"),
])
def test_phase_mapping(js, stage, step, steps, want):
    assert js(f"PROG.phaseName(PROG.nextPhase(0, {json.dumps(stage)}, {json.dumps(step)}, {json.dumps(steps)}))") == want


def test_phase_words_are_the_ruled_sentences(js):
    words = js("['read','back','front','finish'].map((k) => window.STR['ST-PH-' + k])")
    assert words == ["Reading photo", "Blurring background", "Blurring foreground", "Finishing"]


def test_phase_never_goes_back_and_other_after_blur_keeps_it(js):
    seq = [["read-photo", None, None], ["prepare", None, None], ["blur", 3, 11], ["other", None, None],
           ["blur", 11, 11], ["other", None, None], ["prepare", None, None], ["finish", None, None], ["blur", 4, 11]]
    got = js(f"(() => {{ let p = 0; return {json.dumps(seq)}.map(([s, k, n]) => PROG.phaseName(p = PROG.nextPhase(p, s, k, n))); }})()")
    assert got == ["read", "read", "back", "back", "front", "front", "front", "finish", "finish"]


def test_no_step_wording_in_the_status_line():
    """'step N of N' moved to the Notes drawer: the status-line stage strings and stageHtml no longer carry it."""
    assert '"ST-blur"' not in STRINGS
    assert not re.search(r'"ST-(?!PH-)', STRINGS)
    sh = re.search(r"function stageHtml\(r, afterPrefix\) \{(.*?)\n\}", APP, re.S).group(1)
    assert "step" not in sh and "ST-PH-" in sh
    assert APP.count('"S-LOG-STEP"') == 1 and re.search(r"function stepLog\(run, k, n\)", APP)


# ---- 3. time left ----

@pytest.mark.parametrize("expected,elapsed,want", [
    (60, 0, ("left", 60)), (60, 27, ("left", 35)), (60, 38, ("left", 20)),   # > 20 s: nearest 5 (22 -> 20)
    (60, 40, ("left", 20)), (60, 42, ("left", 18)), (60, 45, ("left", 16)),  # 10..20 s: nearest 2
    (60, 50, ("left", 10)), (60, 50.6, ("left", 9)), (60, 55.6, ("left", 4)),  # < 10 s: nearest 1
    (60, 59.7, ("left", 1)), (60, 60, ("left", 1)), (9, 8.99, ("left", 1)),  # never 0
    (60, 60.01, ("longer", 60)), (60, 62.9, ("longer", 62)), (9, 14, ("longer", 14)),
])
def test_time_left_rounding_and_longer_switch(js, expected, elapsed, want):
    r = js(f"PROG.timeLeft({expected}, {elapsed})")
    assert (r["id"], r["n"]) == want


def test_time_sentences(js):
    s = js("[window.STR['S-LEFT'], window.STR['S-LONGER']]")
    assert s[0].replace("{s}", "30") == "about 30 s left"
    assert s[1].replace("{s}", "62") == "longer than usual, 62 s"


# ---- 1. bar ----

def test_bar_is_time_based_capped_and_never_decreases(js):
    # elapsed jumps around (clock jitter), and the expected time grows mid-run (a full size turned into an export)
    seq = [[0, 9], [2, 9], [1.5, 9], [4.5, 9], [8.9, 9], [20, 9], [21, 60], [30, 60], [29, 9], [100, 9]]
    got = js(f"(() => {{ let f = 0; return {json.dumps(seq)}.map(([e, x]) => (f = PROG.barFrac(f, e, x))); }})()")
    assert got[0] == 0 and all(b >= a for a, b in zip(got, got[1:])), got
    assert max(got) == pytest.approx(0.92) and got[1] == pytest.approx(2 / 9)
    assert js("PROG.CAP") == pytest.approx(0.92)


def test_bar_wiring_has_no_step_fraction_and_holds_while_stopping():
    us = re.search(r"function updateStatus\(\) \{(.*?)\n\}", APP, re.S).group(1)
    assert "r.step" not in us and "r.steps" not in us
    assert re.search(r"if \(!r\.stopReq\) r\.frac = PROG\.barFrac\(r\.frac,", us)
    # opening a photo: the bar is hidden and only the wheel turns; the wheel also turns during any render
    assert 'pr.classList.toggle("on", !S.opening && (!!r || flash))' in us
    assert '$("spin").classList.toggle("on", !!S.opening || !!r)' in us
    assert '"ind"' not in APP
    css = (WEB / "app.css").read_text()
    assert re.search(r"#progress \{[^}]*height: 3px[^}]*background: var\(--track\)", css)
    assert re.search(r"#progress i \{[^}]*height: 3px[^}]*background: var\(--active\)", css)
    assert re.search(r"#progress\.bg i \{ background: var\(--active-dim\)", css)
    assert re.search(r"#spin \{[^}]*width: 12px[^}]*border: 1\.5px solid var\(--track\); border-top-color: var\(--active\); animation: spin", css)
    assert '<span id="spin" aria-hidden="true"></span>' in (WEB / "index.html").read_text()
    assert re.search(r"#photo\.drag \{[^}]*outline: 2px solid var\(--active\)", css)
    rm = css[css.index("prefers-reduced-motion"):]
    assert "#progress i { transition: none; }" in rm and re.search(r"#spin \{ animation: none;", rm)


# ---- expected-time learning ----

def test_seeds_and_keys(js):
    assert js("[PROG.runKey('preview'), PROG.runKey('full', 'auto'), PROG.runKey('full', 'full'), "
              "PROG.runKey('full', 4096), PROG.runKey('export', 2048), PROG.runKey('export', 'full')]") == \
        ["preview", "full:full", "full:full", "full:4096", "export:2048", "export:full"]
    assert js("['preview', 'full:full', 'export:2048', 'full:4096'].map((k) => PROG.expectedFor({}, k))") == [9, 60, 60, 60]


def test_second_run_uses_first_runs_elapsed(js):
    got = js("(() => { const st = {}; const a = PROG.expectedFor(st, PROG.runKey('preview'));"
             " PROG.learn(st, PROG.runKey('preview'), 4.2); const b = PROG.expectedFor(st, PROG.runKey('preview'));"
             " PROG.learn(st, PROG.runKey('full', 'auto'), 46); const c = PROG.expectedFor(st, PROG.runKey('full', 'full'));"
             " const d = PROG.expectedFor(st, PROG.runKey('export', 'full'));"
             " PROG.learn(st, 'preview', 0); PROG.learn(st, 'preview', NaN); const e = PROG.expectedFor(st, 'preview');"
             " return [a, b, c, d, e]; })()")
    assert got == [9, 4.2, 46, 60, 4.2]


def test_only_a_real_render_teaches(js):
    """F1 + F4: a held/instant answer (elapsedS 0.0), a sub-second finish and a sleeping machine (> 30 min) teach nothing."""
    got = js("""(() => { const st = {}, out = [];
        PROG.learnFrom(st, 'export:full', 4.3, 4.4); out.push(PROG.expectedFor(st, 'export:full'));
        PROG.learnFrom(st, 'export:full', 0.0, 0.003); out.push(PROG.expectedFor(st, 'export:full'));
        PROG.learnFrom(st, 'export:full', 0.6, 0.7); out.push(PROG.expectedFor(st, 'export:full'));
        PROG.learnFrom(st, 'export:full', 3601, 3601); out.push(PROG.expectedFor(st, 'export:full'));
        PROG.learnFrom(st, 'export:full', 1800, 1800); out.push(PROG.expectedFor(st, 'export:full'));
        PROG.learnFrom(st, 'preview', 5000, 5000); out.push(PROG.expectedFor(st, 'preview'));
        PROG.learnFrom(st, 'preview', null, 3.5); out.push(PROG.expectedFor(st, 'preview'));
        PROG.learnFrom(st, 'preview', undefined, 0.2); out.push(PROG.expectedFor(st, 'preview'));
        return out; })()""")
    assert got == [4.3, 4.3, 4.3, 4.3, 1800, 9, 3.5, 3.5]
    # after an instant export the next export still reads a real estimate, not "longer than usual, 0 s"
    t = js("(() => { const st = {}; PROG.learnFrom(st, 'export:full', 0, 0.1); return PROG.timeLeft(PROG.expectedFor(st, 'export:full'), 0.3); })()")
    assert t == {"id": "left", "n": 60}
    # the page wires learnFrom with the bridge's elapsedS, and only for a run that was not stopped
    assert "PROG.learnFrom(S.learned, run.key, evt.elapsedS, runSecs(run))" in APP and "PROG.learn(S.learned" not in APP


def test_longer_than_usual_is_never_0_s(js):
    assert js("[PROG.timeLeft(0.05, 0.3), PROG.timeLeft(0, 0.01)].map((t) => [t.id, t.n])") == [["longer", 1], ["longer", 1]]


def test_memory_retry_continues_the_run(js):
    """F2: the retry keeps clock, key, expected time, bar floor and the background flag (set before any status update)."""
    got = js("""(() => { const was = { t0: 100, key: 'full:full', exp: 46, frac: 0.46, bg: true };
        const r = PROG.inherit({ kind: 'full', t0: 900, key: 'full:4096', exp: 60, frac: 0, size: 4096 }, was);
        const f = PROG.barFrac(r.frac, 1, r.exp);
        return [r.t0, r.key, r.exp, r.frac, r.bg, f, PROG.inherit({ t0: 5, frac: 0 }, null).t0]; })()""")
    assert got == [100, "full:full", 46, 0.46, True, 0.46, 5]
    assert "startFullNow(evt.suggestionPx, false, was)" in APP and "lensId: was.lensId, focus: was.focus }, was)" in APP
    assert re.search(r"const run = PROG\.inherit\(stampRun\(\{ kind: \"full\".*?\), prev\);", APP)
    assert re.search(r"const run = PROG\.inherit\(stampRun\(\{ kind: \"export\".*?\), prev\);", APP)


@pytest.mark.parametrize("st,want", [
    ("{run: null, autoAt: 1234, pendingFull: null}", ["cancel-auto", True]),
    ("{run: {kind: 'full', bg: true}, autoAt: 0, pendingFull: null}", ["stop", True]),
    ("{run: {kind: 'full', bg: false}, autoAt: 0, pendingFull: null}", ["stop", True]),  # Team Lead: any full size
    ("{run: {kind: 'preview'}, autoAt: 0, pendingFull: {size: 'full'}}", ["stop", False]),
    ("{run: {kind: 'export'}, autoAt: 0, pendingFull: null}", ["none", False]),
    ("{run: {kind: 'full', bg: true, stopReq: 5}, autoAt: 0, pendingFull: null}", ["none", False]),
    ("{run: null, autoAt: 0, pendingFull: {size: 'full'}}", ["drop-pending", False]),
    ("{run: null, autoAt: 0, pendingFull: null}", ["none", False]),
])
def test_escape_cancels_the_automatic_full_size(js, st, want):
    """F3 (Team Lead rulings): Esc in the countdown cancels it; Esc on any full size (auto or F) stops it; both keep auto off."""
    e = js(f"PROG.escape({st})")
    assert [e["action"], e["autoOff"]] == want


def test_escape_wiring_and_rearm_sites():
    esc_block = APP[APP.index('if (k === "Escape") {'):]
    esc_block = esc_block[:esc_block.index("return;\n  }")]
    assert "PROG.escape({ run: S.run, autoAt: S.autoAt, pendingFull: S.pendingFull })" in esc_block
    assert "if (e.autoOff) S.autoOff = true;" in esc_block and 'e.action === "cancel-auto") { cancelAuto();' in esc_block
    sa = re.search(r"function scheduleAuto\(\) \{(.*?)\n\}", APP, re.S).group(1)
    assert "S.autoOff ||" in sa
    # re-armed only by a tap (setFocus), a lens switch (selectLens) or a newly opened photo (openPath)
    for fn in ("selectLens", "setFocus", "openPath"):
        body = re.search(r"function " + fn + r"\(.*?\) \{(.*?)\n\}", APP, re.S).group(1)
        assert "S.autoOff = false" in body, fn
    assert APP.count("S.autoOff = false") == 3
    # F still works: startFull does not look at autoOff
    assert "autoOff" not in re.search(r"function startFull\(size, exact\) \{(.*?)\n\}", APP, re.S).group(1)


def test_notes_drawer_keeps_the_last_200_lines(js):
    got = js("(() => { const l = []; for (let i = 0; i < 450; i++) { l.push(i); PROG.capNotes(l, 200); } return [l.length, l[0], l[199]]; })()")
    assert got == [200, 250, 449]
    assert "const NOTES_MAX = 200;" in APP and APP.count("PROG.capNotes(S.notes, NOTES_MAX)") == 2


# ---- 4. the automatic full size is announced ----

def test_countdown_values(js):
    assert js("[3000, 2999, 2001, 2000, 1500, 1000, 1, 0, -5].map(PROG.countdown)") == [3, 3, 3, 2, 2, 1, 1, 1, 1]


def test_auto_full_size_sentences(js):
    s = js("[window.STR['S-FS-COUNTDOWN'], window.STR['S-FS-BG'], window.STR['S-FS-READY'], window.STR['S-PREVIEW-TOOK']]")
    assert [s[0].replace("{n}", str(n)) for n in (3, 2, 1)] == [
        "Preview ready. Full size starts in 3 s", "Preview ready. Full size starts in 2 s", "Preview ready. Full size starts in 1 s"]
    assert s[1] + ", about 30 s left" == "Full size in the background, about 30 s left"
    assert s[2].replace("{s}", "46") == "Full size ready, 46 s. Zoom in to see the blur."
    assert "{s}" in s[3]  # the preview's finished line keeps its elapsed time


def test_auto_timer_delay_and_cancel_sites_unchanged():
    sa = re.search(r"function scheduleAuto\(\) \{(.*?)\n\}", APP, re.S).group(1)
    assert sa.lstrip().startswith("cancelAuto();") and "}, 3000);" in sa and "S.autoAt = now() + 3000" in sa
    assert "clearTimeout(S.autoTimer)" in re.search(r"function cancelAuto\(\) \{(.*?)\}", APP).group(1)
    assert APP.count("clearTimeout(S.autoTimer)") == 1  # every other clear goes through cancelAuto (which zeroes autoAt)


def test_phase_word_is_lowercase_after_a_prefix():
    """Team Lead 2026-12-05: "Preview: blurring background, ..."; the export row (no prefix) keeps the capital."""
    sh = re.search(r"function stageHtml\(r, afterPrefix\) \{(.*?)\n\}", APP, re.S).group(1)
    assert "afterPrefix ? w.charAt(0).toLowerCase() + w.slice(1) : w" in sh
    jt = re.search(r"function jobText\(r\) \{(.*?)\n\}", APP, re.S).group(1)
    assert "esc(STR[PREF[r.kind]]) + stageHtml(r, true)" in jt
    xr = re.search(r'rr \? stageHtml\(rr\) : ""', APP)
    assert xr, "export row l2 uses the capitalised phase word"
