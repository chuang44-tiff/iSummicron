"""The packaged app's memory limit and what the window does with it (simulated memory sizes)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from summicron.gui import _core
from summicron.render import convolve

REPO = Path(__file__).resolve().parents[2]
WEB = REPO / "summicron" / "gui" / "web"
GIB = 1024**3


@pytest.mark.parametrize("ram,want", [(8, 2048), (16, 4096), (24, None)])
def test_every_lens_gets_a_preview_and_the_export_limit(monkeypatch, ram, want):
    monkeypatch.setenv("ISUMMICRON_MAX_BYTES", str(min(convolve.MAX_BYTES, int(ram * GIB * 0.6))))
    for lens_id in _core.lens_ids():
        assert _core.estimate_peak_bytes(2048, 1536, lens_id) <= convolve._budget_bytes(), lens_id
    assert _core.memory_max_px(4284, 5712) == want


# ---- the page's pure logic (JavaScriptCore) ----

_APP = (WEB / "app.js").read_text()
_m = re.search(r"/\* <limit-logic>.*?\*/\n(.*?)/\* </limit-logic> \*/", _APP, re.S)
BLOCK = _m.group(1) if _m else ""


@pytest.fixture(scope="module")
def js():
    objc = pytest.importorskip("objc")
    path = Path("/System/Library/Frameworks/JavaScriptCore.framework")
    if not path.exists():
        pytest.skip("JavaScriptCore not available")
    objc.loadBundle("JavaScriptCore", {}, bundle_path=str(path))
    ctx_class = objc.lookUpClass("JSContext")

    def run(expr: str):
        ctx = ctx_class.alloc().init()
        v = ctx.evaluateScript_(BLOCK + "\nJSON.stringify((() => { return " + expr + "; })())")
        assert ctx.exception() is None, ctx.exception().toString()
        return json.loads(v.toString())
    return run


def test_export_sizes_offered(js):
    offered = "['full','4096','2048'].filter((v) => LIM.allowed(v, 5712, 0, {}))"
    assert js(offered.format(0)) == ["full", "4096", "2048"]
    assert js(offered.format(4096)) == ["4096", "2048"]
    assert js(offered.format(2048)) == ["2048"]
    assert js("[LIM.pick('full',5712,0,4096), LIM.pick('full',5712,0,2048), LIM.pick('full',5712,2048,0),"
              " LIM.pick('full',5712,0,0)]") == ["4096", "2048", "2048", "full"]


def test_memory_reduced_and_crash_sentence(js):
    assert js("[LIM.memoryReduced({scale:0.5,reducedBy:'guard'}, 2048),"
              " LIM.memoryReduced({scale:0.7,reducedBy:'memory-cap'}, 4096),"
              " LIM.memoryReduced({scale:0.7,reducedBy:'memory-cap'}, 0),"
              " LIM.memoryReduced({scale:0.4,reducedBy:'lens-limit'}, 2048),"
              " LIM.memoryReduced({scale:0.4,reducedBy:null}, 2048),"
              " LIM.memoryReduced(null, 2048)]") == [True, True, False, False, False, False]
    assert js("[LIM.crashId(false), LIM.crashId(true)]") == ["S-ERR-INTERNAL-FIRST", "S-ERR-INTERNAL"]


_REFUSALS = {
    "no-job": "({ then: (f) => { f({ jobId: null }); return { catch: () => {} }; } })",
    "error": "({ then: (f) => { f({ error: 'bad-input' }); return { catch: () => {} }; } })",
    "rejected": "({ then: () => ({ catch: (f) => f({ name: 'TypeError' }) }) })",
}


@pytest.mark.parametrize("path", sorted(_REFUSALS))
def test_a_refused_automatic_full_size_is_tried_once(js, path):
    def cut(a, b):
        return _APP[_APP.index(a):_APP.index(b)]
    code = cut("function startFull(", "function requestStop") + cut("function jobEnded", "function showError")
    stubs = """
    var queue = [], sizes = [], errors = [];
    const setTimeout = (f) => queue.push(f), clearTimeout = () => { queue = []; }, now = () => 0;
    const stampRun = (r) => r, PROG = { inherit: (r) => r }, fullMatch = () => null;
    const updateRail = () => {}, updateStatus = () => {}, updateAll = () => {}, placeMark = () => {};
    const showError = (e) => errors.push(e.kind);
    const B = { startFullSize: (p) => { sizes.push(p.size); return REPLY; } };
    const S = { photo: { imageId: 'a' }, lensId: '35', focus: [0.4, 0.4], fmode: 'auto', noFit: '',
                prev: { 35: { focus: [0.4, 0.4] } } };
    const eq = (a, b) => a.join() === b.join();
    const run = () => { for (let i = 0; i < 6 && queue.length; i++) queue.shift()(); };
    const autos = () => sizes.filter((s) => s === 'auto').length;
    """.replace("REPLY", _REFUSALS[path])
    steps = """
    const out = {};
    scheduleAuto(); run(); out.first = autos(); out.errors = errors.slice();
    startFull('full'); out.pressF = sizes[sizes.length - 1]; out.autoAfterF = autos();
    queue = []; S.focus = [0.5, 0.5]; S.prev['35'] = { focus: [0.5, 0.5] }; scheduleAuto(); run(); out.newFocus = autos();
    S.lensId = '50'; S.prev['50'] = { focus: [0.5, 0.5] }; scheduleAuto(); run(); out.newLens = autos();
    S.photo = { imageId: 'b' }; S.noFit = ''; S.focus = [0.6, 0.6]; S.prev['50'] = { focus: [0.6, 0.6] };
    scheduleAuto(); run(); out.newPhoto = autos();
    return out;
    """
    got = js("(() => {" + stubs + code + steps + "})()")
    shown = {"no-job": [], "error": ["bad-input"], "rejected": ["internal"]}[path]
    assert got == {"first": 1, "errors": shown, "pressF": "full", "autoAfterF": 1,
                   "newFocus": 2, "newLens": 3, "newPhoto": 4}


# an accepted run that fails later: (events sent to each new run, start requests per automatic attempt)
_LATE = {
    "error": (["{kind: 'internal'}"], ["auto"]),
    "memory-then-retry-fails": (["{kind: 'memory', suggestionPx: 2496}"], ["auto", 2496]),
    "tiled-then-exact-fails": (["{kind: 'tiled-refused'}"], ["auto", "auto"]),
    "no-full-pixels": (["null"], ["auto"]),   # the stub's "done" without pixels
}


def _page(late):
    """The page's full-size scheduling and event handling over a bridge that accepts every start."""
    def cut(a, b):
        return _APP[_APP.index(a):_APP.index(b)]
    code = (cut("function startFull(", "function requestStop") + cut("function jobEnded", "function showError")
            + cut("async function onDone", "/* --- open --- */").replace("window.bridgeEvent", "var unused"))
    stubs = """
    var queue = [], sizes = [], errors = [], jobs = 0;
    const setTimeout = (f) => queue.push(f), clearTimeout = () => { queue = []; }, now = () => 0;
    const stampRun = (r) => r, fullMatch = () => null, runSecs = () => 0, fmt = () => '', logLine = () => {};
    const PROG = { inherit: (r, p) => { if (p) r.bg = !!p.bg; return r; } };
    const updateRail = () => {}, updateStatus = () => {}, updateAll = () => {}, placeMark = () => {};
    const showError = (e) => errors.push(e.kind);
    const B = { startFullSize: (p) => { sizes.push(p.size); const id = 'j' + (++jobs);
                return { then: (f) => { f({ jobId: id }); return { catch: () => {} }; } }; } };
    const S = { photo: { imageId: 'a' }, lensId: '35', focus: [0.4, 0.4], fmode: 'auto', noFit: '', retried: {},
                ended: new Set(), prev: { 35: { focus: [0.4, 0.4] } } };
    const eq = (a, b) => a.join() === b.join();
    const EVENT = LATE;
    const send = () => handleEvent(EVENT === null ? { type: 'done', jobId: S.run.jobId, demoNoFull: true }
                                                  : Object.assign({ type: 'error', jobId: S.run.jobId }, EVENT));
    const drain = () => { for (let i = 0; i < 6 && (S.run || queue.length); i++) { if (S.run) send(); else queue.shift()(); } };
    const at = (lens, f) => { S.lensId = lens; S.focus = [f, f]; S.prev[lens] = { focus: [f, f] }; };
    """.replace("LATE", late)
    return stubs + code


@pytest.mark.parametrize("path", sorted(_LATE))
def test_an_automatic_full_size_that_fails_later_is_not_repeated(js, path):
    events, per = _LATE[path]
    steps = """
    const out = {}, take = () => sizes.splice(0);
    scheduleAuto(); drain(); out.first = take();
    startFull('full'); out.pressF = sizes[0]; drain(); out.fRuns = take().filter((s) => s === 'auto');
    at('35', 0.5); scheduleAuto(); drain(); out.newFocus = take();
    at('50', 0.5); scheduleAuto(); drain(); out.newLens = take();
    S.photo = { imageId: 'b' }; S.noFit = ''; at('50', 0.6); scheduleAuto(); drain(); out.newPhoto = take();
    return out;
    """
    got = js("(() => {" + _page(events[0]) + steps + "})()")
    assert got == {"first": per, "pressF": "full", "fRuns": [], "newFocus": per, "newLens": per, "newPhoto": per}


@pytest.mark.parametrize("event", ["{kind: 'internal'}", "{kind: 'memory', suggestionPx: 2496}", "{kind: 'tiled-refused'}",
                                   "{type: 'cancelled'}"])
def test_a_replaced_or_cancelled_run_is_not_recorded_as_refused(js, event):
    steps = """
    scheduleAuto(); queue.shift()(); S.run.stopReq = 1; at('35', 0.5); send();
    const out = { starts: sizes.length, noFit: S.noFit, errors: errors, run: S.run };
    scheduleAuto(); out.timers = queue.length;
    return out;
    """
    got = js("(() => {" + _page(event) + steps + "})()")
    assert got["starts"] == 1 and got["noFit"] == "" and got["errors"] == [] and got["run"] is None
    assert got["timers"] >= 1
