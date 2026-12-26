"""Adversarial probes of the focus button and scroll zoom.

Pure pieces run in JavaScriptCore; strings and the key sheet are read from the page's own files.
Tests named ``test_G<n>_*`` are regression guards for bugs these probes found, since fixed.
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
HTML = (WEB / "index.html").read_text()
JSC = Path("/System/Library/Frameworks/JavaScriptCore.framework")
_m = re.search(r"/\* <input-logic>.*?\*/\n(.*?)/\* </input-logic> \*/", APP, re.S)
BLOCK = _m.group(1) if _m else ""
NEW_KEYS = ("S-SETFOCUS", "S-ARMED-HINT", "S-FOCUS-PRESS", "T-SETFOCUS", "T-PHOTO",
            "S-FOCUS-REPICK", "S-FOCUS-PRESS-FIRST")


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


# ---------------- arm state machine ----------------

@pytest.mark.parametrize("ev", ["blur", "lens", "export", "drag", "wheel", "", None, "BUTTON", "Key"])
def test_unknown_events_never_arm(js, ev):
    for armed in (False, True):
        r = js(f"FOC.next({str(armed).lower()}, {json.dumps(ev)}, true)")
        assert r["armed"] is False and r["setFocus"] is False


def test_random_event_sequences_give_at_most_one_pick_per_arm(js):
    got = js("""(() => { const evs = ["button","key","click","esc","open","close"]; let seed = 7;
        const rnd = () => (seed = (seed * 1103515245 + 12345) % 2147483648) / 2147483648;
        let bad = 0;
        for (let n = 0; n < 4000; n++) { let a = false, arms = 0, picks = 0;
          for (let i = 0; i < 30; i++) { const ev = evs[Math.floor(rnd() * evs.length)], photo = rnd() > 0.1;
            const was = a, t = FOC.next(a, ev, photo); if (!was && t.armed) arms++; if (t.setFocus) { picks++; if (!was) bad++; }
            if (t.armed && !photo) bad++; a = t.armed; }
          if (picks > arms) bad++; }
        return bad; })()""")
    assert got == 0


# ---------------- wheel ----------------

@pytest.mark.parametrize("dy,mode", [(float("nan"), 0), (float("inf"), 0), (-float("inf"), 1), (1e308, 2), (-1e308, 2)])
def test_wheel_factor_is_finite_and_bounded(js, dy, mode):
    v = js(f"FOC.wheelFactor({json.dumps(dy) if math.isfinite(dy) else ('NaN' if math.isnan(dy) else ('Infinity' if dy > 0 else '-Infinity'))}, {mode})")
    assert v is not None and math.isfinite(v) and math.exp(-80 * 0.003) - 1e-9 <= v <= math.exp(80 * 0.003) + 1e-9


def test_wheel_direction_and_modes(js):
    f = js("[FOC.wheelFactor(-100,0), FOC.wheelFactor(100,0), FOC.wheelFactor(-3,1), FOC.wheelFactor(-1,2), FOC.wheelFactor(0,0)]")
    assert f[0] > 1 > f[1] and f[2] > 1 and f[3] > 1 and f[4] == 1
    # line and page modes hit the same clamp as a big pixel delta
    assert f[3] == pytest.approx(f[0]) and f[2] == pytest.approx(math.exp(48 * 0.003))


def test_wheel_flood_is_symmetric(js):
    """A trackpad sends many tiny deltas: 1000 x -0.5 then 1000 x +0.5 returns to the start (no drift)."""
    v = js("(() => { let z = 1; for (let i = 0; i < 1000; i++) z *= FOC.wheelFactor(-0.5, 0);"
           " for (let i = 0; i < 1000; i++) z *= FOC.wheelFactor(0.5, 0); return z; })()")
    assert v == pytest.approx(1.0, abs=1e-9)


# ---------------- strings, key sheet, fence ----------------

def _str_map():
    return dict(re.findall(r'^\s*"([A-Z][A-Z0-9]*-[A-Za-z0-9-]+)":\s*"((?:[^"\\]|\\.)*)"', STRINGS, re.M))


def test_new_keys_exist_and_are_used():
    keys = _str_map()
    for k in NEW_KEYS:
        assert k in keys, k
        assert f'"{k}"' in APP or f'data-s="{k}"' in HTML, f"{k} unused"


def test_the_no_focus_point_sentence_is_gone():
    assert "S-FOCUS-TAP" not in STRINGS and "S-FOCUS-TAP" not in APP and "S-FOCUS-TAP" not in HTML


def test_new_sentences_pass_the_fence():
    brand = re.compile("|".join(x[::-1] for x in ("norcimmu", "acieL", "ztieL")), re.I)
    keys = _str_map()
    rows = re.search(r'"K-ROWS": \[(.*?)\n  \]', STRINGS, re.S).group(1)
    for s in [keys[k] for k in NEW_KEYS] + [rows]:
        assert "--" not in s and ("/Us" + "ers/") not in s and not brand.search(s), s


def test_G5_key_sheet_option_click_row_says_while_zoomed():
    """Option-click sets focus 'at any zoom' (onTap no longer checks S.view.z); the key sheet still says
    'Set the focus point while zoomed'."""
    row = re.search(r'\["⌥-click", "([^"]*)"\]', STRINGS).group(1)
    assert "zoomed" not in row, row


def test_key_sheet_has_no_scroll_to_pan_row():
    rows = re.search(r'"K-ROWS": \[(.*?)\n  \]', STRINGS, re.S).group(1)
    assert "Two-finger scroll" not in rows and '"Scroll, pinch, ⌘-scroll"' in rows


def test_set_focus_button_is_disabled_without_a_photo():
    assert re.search(r'fb\.disabled = !S\.photo', APP)
    assert 'id="fset"' in HTML and 'type="button"' in HTML[HTML.index('id="fset"') - 40:HTML.index('id="fset"') + 80]
