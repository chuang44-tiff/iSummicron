"""s36: the focus button (armed focus pick) and scroll-to-zoom (RULINGS 2026-12-05, focus button and scroll zoom).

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
    (True, {}, True, ["pick", False]),                                     # G3/G4: an armed click never completes a double-click
    (False, {"altKey": True}, False, ["direct", False]),                   # Option-click: direct, any zoom
    (True, {"altKey": True}, True, ["direct", False]),
    (False, {"ctrlKey": True}, False, ["ignore", False]),                  # G7: ctrl-click is a right-click on macOS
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
    assert 'addEventListener("blur", () => armEvent("close"));' in APP                                            # G6
    assert 'document.addEventListener("visibilitychange", () => { if (document.hidden) armEvent("close"); });' in APP


def test_armed_hint_leads_and_the_run_text_stays():
    """G1: with a run the hint is prepended ("hint · run text"); without one the hint stands alone; problems and opening win."""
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
    for k, v in (("S-SETFOCUS", "Set focus"), ("S-ARMED-HINT", "Click the photo to set focus"),
                 ("S-FOCUS-PRESS", "Press Set focus (A), then click the photo.")):
        assert f'"{k}": "{v}"' in STRINGS
    assert re.search(r'#fset\[aria-pressed="true"\] \{ border-color: var\(--active\); color: var\(--active\); \}', CSS)
    assert "body.armed #photo" in CSS and re.search(r"#photo \{[^}]*cursor: default", CSS)
    assert "--scale" not in re.search(r"/\* the focus button.*?(?=\n#photo|\n\S*\n)", CSS, re.S).group(0).split("*/", 1)[1]
    assert "fb.disabled = !S.photo" in APP
    # status hints: armed, and the one after opening a photo
    mh = re.search(r"function messageHtml\(\) \{(.*?)\n\}", APP, re.S).group(1)
    bm = re.search(r"function baseMessage\(\) \{(.*?)\n\}", APP, re.S).group(1)
    assert 'if (S.photo && !S.focus) return { h: fmt("S-FOCUS-PRESS") };' in bm and 'fmt("S-ARMED-HINT")' in mh


def test_key_sheet_rows():
    rows = re.search(r'"K-ROWS":\s*\[(.*?)\n\s*\]', STRINGS, re.S).group(1)
    pairs = re.findall(r'\["([^"]+)",\s*"([^"]*)"\]', rows)
    d = dict(pairs)
    assert d["A"] == "Arm one focus pick" and d["Click (after A)"] == "Set the focus point" and "⌥-click" in d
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
    """Auditor 2: an armed pick and an open key sheet, drawer, export form or test panel never overlap."""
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
    assert bm.index('S-FS-COUNTDOWN') < bm.index("const R = sr();")
