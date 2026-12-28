"""The focus button (armed focus pick) and scroll-to-zoom.

The pure pieces live in the ``<input-logic>`` block of ``web/app.js`` and run in JavaScriptCore through pyobjc (macOS only;
skipped without it). The wiring is checked against the page source.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

WEB = Path(__file__).resolve().parents[2] / "summicron" / "gui" / "web"
APP = (WEB / "app.js").read_text()
STRINGS = (WEB / "strings.js").read_text()
CSS = (WEB / "app.css").read_text()
HTML = (WEB / "index.html").read_text()
JSC = Path("/System/Library/Frameworks/JavaScriptCore.framework")
_m = re.search(r"/\* <input-logic>.*?\*/\n(.*?)/\* </input-logic> \*/", APP, re.S)
BLOCK = _m.group(1) if _m else ""


@pytest.fixture(scope="module")
def js():
    objc = pytest.importorskip("objc")
    if not JSC.exists():
        pytest.skip("JavaScriptCore not available")
    objc.loadBundle("JavaScriptCore", {}, bundle_path=str(JSC))
    JSContext = objc.lookUpClass("JSContext")

    def run(expr: str):
        ctx = JSContext.alloc().init()
        v = ctx.evaluateScript_("var window = {};\n" + STRINGS + "\n" + BLOCK + "\nJSON.stringify((() => { return " + expr + "; })())")
        exc = ctx.exception()
        if exc is not None:
            raise AssertionError(f"JS exception: {exc.toString()}")
        return json.loads(v.toString())
    return run


def test_block_is_pure():
    assert BLOCK
    for bad in (r"\bdocument\b", r"\bwindow\b", r"\bSTR\b", r"\$\(", r"\bS\.", r"\bperformance\b"):
        assert not re.search(bad, BLOCK), bad


# ---- the arm state machine ----

@pytest.mark.parametrize("armed,ev,photo,want", [
    (False, "button", True, [True, False, False]),
    (True, "button", True, [False, False, False]),      # the button again cancels
    (False, "key", True, [True, False, False]),
    (True, "key", True, [False, False, False]),         # A again cancels
    (False, "button", False, [False, False, False]),    # no photo: cannot arm
    (False, "key", False, [False, False, False]),
    (True, "click", True, [False, False, True]),        # the next click sets the focus and disarms
    (False, "click", True, [False, False, False]),      # a plain click does nothing
    (False, "click", False, [False, False, False]),
    (True, "esc", True, [False, True, False]),          # Esc while armed only disarms
    (False, "esc", True, [False, False, False]),        # Esc unarmed is not consumed (the other Esc rules run)
    (True, "open", True, [False, False, False]),        # a photo opening never arms, and disarms
    (False, "open", True, [False, False, False]),
    (True, "close", False, [False, False, False]),
])
def test_arm_transitions(js, armed, ev, photo, want):
    r = js(f"FOC.next({str(armed).lower()}, {json.dumps(ev)}, {str(photo).lower()})")
    assert [r["armed"], r["consumed"], r["setFocus"]] == want


def test_one_pick_per_arm_sequence(js):
    got = js("""(() => { let a = false, picks = 0; const go = (ev) => { const t = FOC.next(a, ev, true); a = t.armed; if (t.setFocus) picks++; return a; };
        const trace = [go("click"), go("key"), go("click"), go("click"), go("button"), go("esc"), go("click"), go("key"), go("button"), go("click")];
        return [trace, picks]; })()""")
    assert got == [[False, True, False, False, True, False, False, True, False, False], 1]


def test_never_armed_by_itself():
    assert "armed: false," in APP[APP.index("const S = {"):APP.index("let G = {")]
    # the only arming paths are the button and the A key; opening a photo disarms
    assert APP.count('armEvent("button")') == 1 and APP.count('armEvent("key")') == 1
    op = re.search(r"async function openPath\(path\) \{(.*?)\n\}", APP, re.S).group(1)
    assert "setArmed(false)" in op
    assert "S.armed = !!on && !!S.photo;" in APP  # no photo, never armed


@pytest.mark.parametrize("armed,mods,dbl,want", [
    (False, {}, False, ["none", False]),                                   # a plain click does nothing
    (False, {}, True, ["zoom", False]),                                    # double-click zoom, unarmed only
    (True, {}, False, ["pick", False]),                                    # the click that uses the arm is a focus pick
    (True, {}, True, ["pick", False]),                                     # an armed click never completes a double-click
    (False, {"altKey": True}, False, ["direct", False]),                   # Option-click: direct, any zoom
    (True, {"altKey": True}, True, ["direct", False]),
    (False, {"ctrlKey": True}, False, ["ignore", False]),                  # ctrl-click is a right-click on macOS
    (True, {"ctrlKey": True}, False, ["ignore", True]),                    # ... and keeps the arm
    (True, {"ctrlKey": True, "altKey": True}, True, ["ignore", True]),
    (False, {"ctrlKey": True}, True, ["ignore", False]),                   # ... and never zooms
])
def test_click_decision(js, armed, mods, dbl, want):
    r = js(f"FOC.click({str(armed).lower()}, {json.dumps(mods)}, {str(dbl).lower()})")
    assert [r["action"], r["armed"]] == want


def test_click_wiring_plain_click_does_nothing_unarmed():
    ot = re.search(r"function onTap\(e\) \{(.*?)\n\}", APP, re.S).group(1)
    assert "FOC.click(S.armed, { altKey: e.altKey, ctrlKey: e.ctrlKey }, dbl)" in ot
    assert 'if (c.action === "ignore") return;' in ot
    assert 'if (c.action === "direct" || c.action === "pick") {' in ot and "lastTap = null; setArmed(false); setFocus(img[0], img[1]); return;" in ot
    assert 'if (c.action === "zoom") { lastTap = null; toggleZoom({ img, box }); return; }' in ot
    assert "undo" not in ot and "undoFocus" not in APP  # a focus pick is never undone by a double-click
    # the empty-state click still opens the file chooser
    assert '$("photo").addEventListener("click", () => { if (!S.photo) chooseAndOpen(); });' in APP


@pytest.mark.parametrize("o,want", [
    ({"photo": True}, True), ({"photo": False}, False), ({"photo": True, "keysOn": True}, False),
    ({"photo": True, "drawerOn": True}, False), ({"photo": True, "xopen": True}, False), ({"photo": True, "tpOn": True}, False),
])
def test_a_key_waits_for_overlays(js, o, want):
    assert js(f"FOC.keyArms({json.dumps(o)})") is want


def test_a_key_wiring_and_window_blur_disarm():
    assert "FOC.keyArms({ photo: !!S.photo, keysOn: S.keysOn, drawerOn: S.drawerOn, xopen: S.xopen, tpOn: S.tpOn })) armEvent(\"key\")" in APP
    assert 'addEventListener("blur", () => armEvent("close"));' in APP                                            # blur disarms
    assert 'document.addEventListener("visibilitychange", () => { if (document.hidden) armEvent("close"); });' in APP


def test_armed_hint_leads_and_the_run_text_stays():
    """With a run the hint is prepended ("hint · run text"); without one the hint stands alone; problems and opening win."""
    mh = re.search(r"function messageHtml\(\) \{(.*?)\n\}", APP, re.S).group(1)
    assert "const m = baseMessage();" in mh and "if (!S.armed || m.problem || S.opening) return m;" in mh
    assert 'return { h: busy ? hint + esc(STR["S-JOIN"]) + m.h : hint };' in mh
    assert '"S-JOIN": " · "' in STRINGS
    assert 'if (S.armed) return' not in re.search(r"function baseMessage\(\) \{(.*?)\n\}", APP, re.S).group(1)


def test_escape_while_armed_is_handled_first():
    ok = APP[APP.index("function onKey(e)"):]
    assert ok.index('if (k === "Escape" && S.armed) { armEvent("esc"); return; }') < ok.index('if (k === "Escape") {')


def test_button_markup_strings_and_styles():
    assert re.search(r'<button id="fset" class="btn" type="button" aria-pressed="false"><span data-s="S-SETFOCUS"></span><span class="k">A</span></button>', HTML)
    assert HTML.index('id="fused"') < HTML.index('id="fset"') < HTML.index('class="spacer"')  # in the Focus panel, under the distance
    for k, v in (("S-SETFOCUS", "Set focus"), ("S-ARMED-HINT", "Now click what should be sharp."),
                 ("S-FOCUS-PRESS", "Press Set focus, then click what should be sharp."),
                 ("S-FOCUS-PRESS-FIRST", "Press Set focus first, then click what should be sharp."),
                 ("S-FOCUS-REPICK", "Now click the photo."), ("S-FOCUS-SUB", "Distance to this spot"),
                 ("T-SETFOCUS", "Press this or the A key, then click what should be sharp (A)"),
                 ("T-PHOTO", "Press Set focus first, then click what should be sharp (A)")):
        assert f'"{k}": "{v}"' in STRINGS
    for src in (STRINGS, APP, HTML):
        assert "S-FOCUS-TAP" not in src
    # armed: blue fill (after the older outline rule, so black text wins); no focus yet: white fill; a stray click: a still ring
    armed = '#fset[aria-pressed="true"] { background: var(--active); color: var(--black); }'
    assert CSS.index('#fset[aria-pressed="true"] { border-color') < CSS.index(armed)
    assert "body.nofocus:not(.armed) #fset { background: var(--paint); border-color: var(--paint); color: var(--black); }" in CSS
    assert "body.missed #fset { outline: 2px solid var(--paint); outline-offset: 3px; }" in CSS
    assert re.search(r'#fset\[aria-pressed="true"\] \{ border-color: var\(--active\); color: var\(--active\); \}', CSS)
    assert "body.armed #photo" in CSS and re.search(r"#photo \{[^}]*cursor: default", CSS)
    assert "--scale" not in re.search(r"/\* the focus button.*?(?=\n#photo|\n\S*\n)", CSS, re.S).group(0).split("*/", 1)[1]
    assert "fb.disabled = !S.photo" in APP
    # status hints: armed, and the one after opening a photo
    mh = re.search(r"function messageHtml\(\) \{(.*?)\n\}", APP, re.S).group(1)
    bm = re.search(r"function baseMessage\(\) \{(.*?)\n\}", APP, re.S).group(1)
    assert 'if (S.photo && !S.focus) return { h: fmt(S.missed ? "S-FOCUS-PRESS-FIRST" : "S-FOCUS-PRESS") };' in bm
    assert 'fmt("S-ARMED-HINT")' in mh


def test_key_sheet_rows():
    rows = re.search(r'"K-ROWS":\s*\[(.*?)\n\s*\]', STRINGS, re.S).group(1)
    pairs = re.findall(r'\["([^"]+)",\s*"([^"]*)"\]', rows)
    d = dict(pairs)
    assert d["A"] == "Set focus: then click what should be sharp" and d["Click (after A)"] == "Set the focus point" and "⌥-click" in d
    assert d["Scroll, pinch, ⌘-scroll"] == "Zoom at the pointer"
    assert "Click" not in d and not any("Two-finger" in k for k in d) and d["Arrows"] == "Nudge the view"
    assert "Drag, Space-drag" in d


# ---- scroll zooms at the pointer ----

def test_wheel_factor_values(js):
    got = js("[0, 100, -100, 400, -400, 2, -2, 1].map((d) => FOC.wheelFactor(d, 0))")
    assert got[0] == 1
    assert got[1] == pytest.approx(0.7866, abs=1e-3) and got[2] == pytest.approx(1.2712, abs=1e-3)  # one mouse notch: modest
    assert got[3] == got[1] and got[4] == got[2]                                                    # clamped per event
    assert got[5] == pytest.approx(0.994, abs=1e-3) and got[6] > 1 and got[7] < 1                  # trackpad deltas stay smooth


def test_wheel_line_mode_and_garbage(js):
    assert js("FOC.wheelFactor(1, 1)") == pytest.approx(js("FOC.wheelFactor(16, 0)"))
    assert js("FOC.wheelFactor(1, 2)") == js("FOC.wheelFactor(80, 0)")
    assert js("[FOC.wheelFactor(NaN, 0), FOC.wheelFactor(Infinity, 0)]") == [1, 1]


def test_wheel_zoom_in_then_out_is_symmetric(js):
    assert js("FOC.wheelFactor(30, 0) * FOC.wheelFactor(-30, 0)") == pytest.approx(1.0)
    assert js("(() => { let z = 1; for (let i = 0; i < 20; i++) z *= FOC.wheelFactor(-100, 0); return z; })()") > 100  # reaches the zoom cap quickly


def test_wheel_wiring():
    wh = re.search(r'box\.addEventListener\("wheel", \(e\) => \{(.*?)\}, \{ passive: false \}\);', APP, re.S).group(1)
    assert "e.preventDefault()" in wh
    assert "zoomAtClient(effZ() * Math.exp(-dy * 0.01), e.clientX, e.clientY)" in wh                 # pinch and cmd-scroll unchanged
    assert "zoomAtClient(effZ() * FOC.wheelFactor(e.deltaY, e.deltaMode), e.clientX, e.clientY)" in wh
    assert "setCenter" not in wh and "deltaX" not in wh  # scroll no longer pans
    zc = re.search(r"function zoomAtClient\(z, clientX, clientY\) \{(.*?)\n\}", APP, re.S).group(1)
    assert "clamp(z, fitScale(), ZMAX)" in zc  # min and max are the existing ones


def test_overlays_disarm_when_they_open():
    """An armed pick and an open key sheet, drawer, export form or test panel never overlap."""
    for fn, marker in (("toggleKeys", "if (on) setArmed(false); S.keysOn = on;"), ("toggleDrawer", "if (on) setArmed(false);"),
                       ("toggleTP", "if (on) setArmed(false); S.tpOn = on;"), ("openExport", "if (on) setArmed(false);")):
        body = re.search(r"function " + fn + r"\(on\) \{(.*?)\n(?:\}|function )", APP + "\nfunction ", re.S).group(1)
        assert marker in body, fn
    oe = re.search(r"function openExport\(on\) \{(.*?)\n\}", APP, re.S).group(1)
    assert oe.index("if (on && !(S.photo && S.focus)) return;") < oe.index("setArmed(false)") < oe.index("S.xopen = on")


def test_armed_hint_also_leads_the_countdown_text():
    mh = re.search(r"function messageHtml\(\) \{(.*?)\n\}", APP, re.S).group(1)
    assert "const busy = !!S.run || (S.autoAt && S.autoAt > now());" in mh
    assert 'return { h: busy ? hint + esc(STR["S-JOIN"]) + m.h : hint };' in mh
    # with no run, base message while the countdown runs is the countdown sentence itself (so "hint · countdown text")
    bm = re.search(r"function baseMessage\(\) \{(.*?)\n\}", APP, re.S).group(1)
    assert bm.index('S-FS-COUNTDOWN') < bm.index("const R = fullMatch();")


# ---- the page's own tap, arm, focus and open functions, run with stubs ----

def _cut(a, b):
    assert APP.count(a) == 1, a
    return APP[APP.index(a):APP.index(b, APP.index(a))]


_STUBS = """
const STR = window.STR, S = { photo: { imageId: 'a' }, focus: null, armed: false, view: { z: 0 }, full: {}, prev: {} };
const calls = [];   // everything that reaches the bridge or schedules a render
let clock = 0, lastTap = null, picWanted = null;
const DBL_MS = 500, DBL_PX = 8, now = () => (clock += 1000);
const els = {}, $ = (id) => els[id] || (els[id] = { innerHTML: '', textContent: '', className: '', setAttribute: () => {} });
const classes = new Set();
const document = { querySelectorAll: () => [], body: { classList: { add: (c) => classes.add(c), remove: (c) => classes.delete(c),
    toggle: (c, on) => (on ? classes.add(c) : classes.delete(c)) } } };
const reply = (r) => ({ then: (f) => { f(r); return { catch: () => {} }; }, catch: () => {} });
const reqs = [];   // the argument of each bridge call, in step with its name in calls
const B = new Proxy({}, { get: (_, name) => (arg) => { calls.push(name); reqs.push(arg);
    return name === 'openImage' ? { imageId: 'b', w: 40, h: 30 } : reply({ depthM: 1.5, jobId: 'j' + calls.length }); } });
const userAction = () => {}, placeMark = () => {}, updateExport = () => {}, toggleZoom = () => {};
const drawAll = () => {}, layout = () => {}, showPicture = () => {}, problemIcon = () => '', sr = () => null, memMax = () => 0;
const LIM = { memoryReduced: () => false }, tiles = new Set(), failCount = new Set(), deadJobs = new Set();
const boxFrac = (e) => [e.clientX / 100, e.clientY / 100], boxToImg = (x, y) => [x, y];
let status = '';
const updateStatus = () => { status = messageHtml().h; };
const tap = (mods) => onTap(Object.assign({ clientX: 30, clientY: 40 }, mods || {}));
let state = () => ({ armed: S.armed, missed: !!S.missed, ring: classes.has('missed'), nofocus: classes.has('nofocus'),
    focus: S.focus, photo: S.photo.imageId, sub: $('fsub').textContent, status: status, calls: calls.slice() });
"""

# the tap tests only need to know that a render was asked for; the lens tests run the real scheduling instead
_INERT = """
const schedulePreview = () => calls.push('schedulePreview'), startFull = () => calls.push('startFull');
const clearTimeout = () => {}, cancelAuto = () => {}, fullMatch = () => null;
"""
_TIMERS = """
let timers = [], tid = 0;
const setTimeout = (f, ms) => { timers.push({ f: f, ms: ms, id: ++tid }); return tid; };
const clearTimeout = (id) => { timers = timers.filter((t) => t.id !== id); };
const fire = () => { const due = timers.filter((t) => t.ms < 1000); timers = timers.filter((t) => t.ms >= 1000); due.forEach((t) => t.f()); };
const lensById = (id) => ['35', '50', 'petzval85'].includes(id), clampXsize = () => {}, updateZoomUI = () => {};
const stampRun = (r) => r, PROG = { inherit: (r) => r, countdown: () => 3 }, jobText = () => "running", elapsedGap = () => "";
/* the picture of the running preview arrived */
const finish = () => { S.prev[S.run.lensId] = { focus: S.run.focus }; jobEnded(S.run); };
"""


@pytest.fixture
def page():
    """Each step is its own evaluation, so an awaited openPath has finished before the next one."""
    objc = pytest.importorskip("objc")
    if not JSC.exists():
        pytest.skip("JavaScriptCore not available")
    objc.loadBundle("JavaScriptCore", {}, bundle_path=str(JSC))
    JSContext = objc.lookUpClass("JSContext")

    def run(*steps: str, scheduling: bool = False) -> list:
        ctx = JSContext.alloc().init()

        def ev(src):
            v = ctx.evaluateScript_(src)
            assert ctx.exception() is None, ctx.exception().toString()
            return v
        helpers = "\n".join(re.search(p, APP, re.M | re.S).group(0) for p in (
            r"^const esc = .*?$", r"^const clamp = .*?$", r"^function fmt\(.*?^\}", r"^const plain = .*?$", r"^const dist = .*?$", r"^const eq = .*?$"))
        extra = [_TIMERS, re.search(r"^const fullMatch = .*?$", APP, re.M).group(0),
                 _cut("function selectLens(id) {", "function showError(e) {")] if scheduling else [_INERT]
        ev("\n".join(["var window = {};", STRINGS, BLOCK, helpers, _STUBS, *extra,
                      _cut("function updateRail()", "/* --- status line --- */"),
                      _cut("function messageHtml()", "function gradeHtml()"),
                      _cut("async function openPath(path)", "/* --- focus --- */"),
                      _cut("let focusSeq = 0;", "/* ================= 8. input"),
                      _cut("function onTap(e)", "function bindPhoto()"),
                      "updateRail(); updateStatus();"]))
        out = []
        for step in steps:
            ev(step)
            out.append(json.loads(ev("JSON.stringify(state())").toString()))
        return out
    return run


def _s(key):
    return re.search(r'"' + key + r'": "([^"]*)"', STRINGS).group(1)


def _asks(st, key):
    assert st["sub"] == _s(key) and st["status"] == _s(key)


def test_a_stray_click_only_points_at_the_button(page):
    before, after = page("", "tap()")
    assert not before["missed"] and not before["ring"] and before["nofocus"]
    _asks(before, "S-FOCUS-PRESS")
    assert after["missed"] and after["ring"] and after["nofocus"]
    assert not after["armed"] and after["focus"] is None and after["calls"] == []
    _asks(after, "S-FOCUS-PRESS-FIRST")


def test_pressing_set_focus_clears_the_ring_and_the_armed_click_picks(page):
    _, pressed, cancelled, _, picked = page("tap()", "armEvent('button')", "armEvent('button')", "armEvent('button')", "tap()")
    assert pressed["armed"] and not pressed["missed"] and not pressed["ring"] and pressed["calls"] == []
    _asks(pressed, "S-ARMED-HINT")
    assert not cancelled["armed"] and not cancelled["ring"]
    _asks(cancelled, "S-FOCUS-PRESS")
    assert picked["focus"] == [0.3, 0.4] and not picked["armed"] and not picked["nofocus"]
    assert not picked["missed"] and not picked["ring"]
    assert picked["calls"] == ["focusInfo", "schedulePreview"]   # so the empty list after a stray click means something


def test_option_click_after_a_stray_click_clears_the_ring(page):
    _, st = page("tap()", "tap({ altKey: true })")
    assert st["focus"] == [0.3, 0.4] and not st["missed"] and not st["ring"] and not st["nofocus"]


def test_opening_another_photo_clears_the_ring(page):
    missed, opened = page("tap()", "openPath('next.heic')")
    assert missed["ring"] and opened["calls"] == ["openImage"] and opened["photo"] == "b"
    assert not opened["missed"] and not opened["ring"] and opened["nofocus"] and not opened["armed"]
    _asks(opened, "S-FOCUS-PRESS")


def test_no_ring_once_a_focus_exists(page):
    picked, again = page("tap({ altKey: true })", "tap()")
    assert not again["missed"] and not again["ring"] and again["focus"] == picked["focus"]
    assert again["calls"] == picked["calls"] and again["sub"] == _s("S-FOCUS-SUB")


def test_choosing_a_new_spot_keeps_the_old_distance(page):
    _, st = page("tap({ altKey: true })", "armEvent('key')")
    assert st["armed"] and st["sub"] == _s("S-FOCUS-REPICK") and st["focus"] == [0.3, 0.4]


# ---- a lens switch keeps the focus: no Set focus press for the new lens ----

_FOCUSED = "S.lensId = '35'; S.fmode = 'auto'; S.focus = [0.3, 0.4]; S.prev['35'] = { focus: [0.3, 0.4] };"
_PREVIEWS = "var previews = () => reqs.filter((r, i) => calls[i] === 'startPreview').map((r) => [r.lensId, r.focusXY]);"
_SEEN = "state = () => ({ lens: S.lensId, focus: S.focus, armed: S.armed, missed: !!S.missed, previews: previews(), calls: calls.slice() });"


def _untouched(states):
    for st in states:
        assert st["focus"] == [0.3, 0.4] and not st["armed"] and not st["missed"]


def test_switching_lenses_keeps_the_focus_and_renders_the_new_lens_with_it(page):
    got = page(_PREVIEWS + _SEEN + _FOCUSED, "selectLens('50'); fire()", "finish()", "selectLens('petzval85'); fire()", "finish()",
               "selectLens('35'); fire()", scheduling=True)
    _untouched(got)
    _, to50, _, to85, held85, back = got
    assert to50["previews"] == [["50", [0.3, 0.4]]]
    assert to85["previews"] == [["50", [0.3, 0.4]], ["petzval85", [0.3, 0.4]]]
    assert back["lens"] == "35" and back["previews"] == held85["previews"]   # 35 already holds this focus: no new preview


def test_switching_lenses_during_a_preview_restarts_it_with_the_same_focus(page):
    got = page(_PREVIEWS + _SEEN + _FOCUSED, "selectLens('50'); fire()", "selectLens('petzval85'); fire()", "jobEnded(S.run)",
               scheduling=True)
    _untouched(got)
    _, running, asked, restarted = got
    assert asked["calls"] == running["calls"] + ["cancel"]                   # the 50 run is stopped first
    assert restarted["previews"] == [["50", [0.3, 0.4]], ["petzval85", [0.3, 0.4]]]
