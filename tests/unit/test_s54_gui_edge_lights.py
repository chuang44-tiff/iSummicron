"""The Edge lights switch: the request field, the render option, and the page.

The setting is part of what a picture IS, like the focus point. Bridge and worker are driven with scripted pools
(no renderer). The page tests run the whole of ``web/app.js`` in JavaScriptCore over a tiny fake document and a
fake bridge (macOS only; skipped without pyobjc). One slow test renders a public photo each way.
"""
from __future__ import annotations

import io
import json
import re
import threading
from pathlib import Path

import numpy as np
import pytest
from _s36_helpers import REPO, FakePool, events, make_bridge, make_real, wait_for
from PIL import Image
from test_s36_gui_progress import APP, JSC, STRINGS
from test_s54_gui_engine import INTERNAL, MEMORY, ScriptPool, _end, err

from summicron.gui import _core, bridge, worker

HTML = (REPO / "summicron" / "gui" / "web" / "index.html").read_text()
FOCUS = [0.4, 0.39]


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv(bridge.ENGINE_ENV, raising=False)


@pytest.fixture
def bridges(tmp_path, monkeypatch):
    made = []

    def make(pool=None):
        b, p, o = make_real(tmp_path, monkeypatch, pool=pool or FakePool(shape=(240, 320)), size=(240, 320))
        made.append(b)
        return b, p, o["imageId"]

    yield make
    for b in made:
        b._close()


def _req(iid, **kw):
    return {"imageId": iid, "lensId": "35", "focusXY": FOCUS, **kw}


def _preview(b, iid, **kw):
    return _end(b, b.startPreview(_req(iid, **kw))["jobId"])


def _full(b, iid, export=False, **kw):
    kw.setdefault("size", "full")
    return _end(b, b.startFullSize(_req(iid, forExport=export, **kw))["jobId"])


def _sent(req):
    return {k: v for k, v in req.items() if k != "out_png"}


# ---- the request field

def test_missing_and_true_make_the_request_of_today(bridges):
    b, pool, iid = bridges()
    a, c = _preview(b, iid), _preview(b, iid, edgeLights=True)
    assert _sent(pool.reqs[0]) == _sent(pool.reqs[1]) and "edge_lights" not in pool.reqs[0]
    assert set(pool.reqs[0]) == {"image_path", "lens_id", "focus_xy", "downres", "engine", "out_png"}
    assert a["settings"]["edgeLights"] is True and c["settings"]["edgeLights"] is True


@pytest.mark.parametrize("bad", [0, 1, None, "false", "off", "true", [], {}])
def test_anything_but_a_bool_is_bad_input(bridges, tmp_path, bad):
    b, pool, iid = bridges()
    stub, sid = make_bridge(tmp_path / "stub", autostart=False)
    for br, i in ((b, iid), (stub, sid)):
        assert br.startPreview(_req(i, edgeLights=bad)) == {"error": "bad-input"}
        for export in (False, True):
            assert br.startFullSize(_req(i, edgeLights=bad, size="full", forExport=export)) == {"error": "bad-input"}
    assert not pool.reqs
    stub._close()


@pytest.mark.parametrize("call", ["preview", "full", "reduced", "export", "exact"])
def test_off_reaches_every_kind_of_render(bridges, call):
    b, pool, iid = bridges()
    if call == "preview":
        d = _preview(b, iid, edgeLights=False)
    else:
        d = _full(b, iid, export=call == "export", edgeLights=False, size=2048 if call == "reduced" else "full",
                  exact=call == "exact")
    assert d["type"] == "done" and d["settings"]["edgeLights"] is False
    assert [r["edge_lights"] for r in pool.reqs] == ["off"]
    if call == "exact":
        assert pool.reqs[0]["engine"] == "reference"


@pytest.mark.parametrize("failure", [INTERNAL, MEMORY])
def test_off_is_kept_by_the_cpu_try_after_a_gpu_failure(bridges, failure):
    pool = ScriptPool(([worker.ENGINE_LINE + "gpu"], err(failure)))
    b, _, iid = bridges(pool)
    d = _preview(b, iid, edgeLights=False)
    assert [(r["engine"], r["edge_lights"]) for r in pool.reqs] == [("gpu", "off"), ("tiled", "off")]
    assert d["type"] == "done" and d["settings"]["edgeLights"] is False


def test_the_record_says_what_the_render_used(bridges):
    """The child's word wins over the request's."""
    def lie(req):
        Image.fromarray(np.zeros((12, 16, 3), np.uint8)).save(req["out_png"])
        return {"status": "done", "png_path": req["out_png"], "w": 16, "h": 12, "scale": 0.05,
                "meta": {"settings": {"edgeLights": True}}}
    b, _, iid = bridges(FakePool(result=lie))
    assert _preview(b, iid, edgeLights=False)["settings"]["edgeLights"] is True


# ---- two jobs that differ only in the setting share nothing

@pytest.mark.parametrize("first", [True, False])
def test_a_held_full_size_of_the_other_setting_is_not_exported_at_once(bridges, first):
    b, pool, iid = bridges()
    _full(b, iid, edgeLights=first)
    same = _full(b, iid, export=True, edgeLights=first)
    assert same["type"] == "done" and len(pool.reqs) == 1          # the held picture answers
    other = _full(b, iid, export=True, edgeLights=not first)
    assert len(pool.reqs) == 2 and other["settings"]["edgeLights"] is (not first)
    assert other["imageUrl"] != same["imageUrl"]


@pytest.mark.parametrize("first", [True, False])
def test_a_running_view_is_not_adopted_by_an_export_of_the_other_setting(bridges, first):
    hold = threading.Event()
    b, pool, iid = bridges(FakePool(hold=hold, shape=(240, 320)))
    view = b.startFullSize(_req(iid, size="full", forExport=False, edgeLights=first))["jobId"]
    assert wait_for(lambda: pool.reqs)
    exp = b.startFullSize(_req(iid, size="full", forExport=True, edgeLights=not first))["jobId"]
    assert exp != view
    hold.set()
    assert _end(b, exp)["settings"]["edgeLights"] is (not first)


@pytest.mark.parametrize("first", [True, False])
def test_stub_keys_carry_the_setting(tmp_path, first):
    b, iid = make_bridge(tmp_path, autostart=False)
    a = b._new_job("view", _req(iid, edgeLights=first))
    same = b._new_job("export", _req(iid, edgeLights=first))
    other = b._new_job("export", _req(iid, edgeLights=not first))
    assert b._same(a, same) and not b._same(a, other) and not b._same(other, a)
    b._close()


def test_stub_holds_by_setting_and_reports_its_prepared_pictures_as_on(tmp_path):
    b, iid = make_bridge(tmp_path)
    j = b.startFullSize(_req(iid, size="full", forExport=False, edgeLights=False))["jobId"]
    assert _end(b, j)["settings"]["edgeLights"] is True
    assert b._held_match(b._new_job("export", _req(iid, edgeLights=False)))[0] == j
    assert b._held_match(b._new_job("export", _req(iid)))[0] is None
    b._close()


# ---- the child

@pytest.mark.parametrize("asked,want", [({}, "auto"), ({"edge_lights": "off"}, "off")])
def test_the_child_passes_the_option_and_reports_it(monkeypatch, tmp_path, asked, want):
    from summicron.render import api

    seen = {}

    def render(opts, on_progress, cancel):
        seen["opts"] = opts

        class R:
            output_u8 = np.zeros((12, 16, 3), np.uint8)

            class diagnostics:
                resolved = {}
                warnings = ()
        return R

    monkeypatch.setattr(api, "render_image", render)
    res = worker.render_job({"image_path": str(tmp_path / "x.heic"), "lens_id": "35", "focus_xy": FOCUS,
                             "downres": 2048, "engine": "tiled", "out_png": str(tmp_path / "o.png"), **asked},
                            lambda s: None, threading.Event())
    assert seen["opts"].edge_lights == want
    assert res["meta"]["settings"]["edgeLights"] is (want == "auto")
    today = api.RenderOptions(image_path=tmp_path / "x.heic", tensor_path=_core.tensor_path("35"),
                              focus_xy=tuple(FOCUS), downres=2048, engine="tiled", save=False)
    assert (seen["opts"] == today) is (want == "auto")


# ---- the page: all of app.js over a fake document and a fake bridge

_DOM = r"""
var window = this;
var clock = 0, timers = [], calls = [], nextJob = 0, listeners = {};
function setTimeout(f, d) { const t = { f, at: clock + (d || 0) }; timers.push(t); return t; }
function clearTimeout(t) { const i = timers.indexOf(t); if (i >= 0) timers.splice(i, 1); }
function setInterval() { return 0; }
function requestAnimationFrame(f) { return setTimeout(f, 0); }
const performance = { now: () => clock };
function classes() { const s = new Set(); return {
  add: (c) => s.add(c), remove: (c) => s.delete(c), contains: (c) => s.has(c),
  toggle: (c, on) => { const v = on === undefined ? !s.has(c) : !!on; if (v) s.add(c); else s.delete(c); return v; } }; }
const ctx2d = new Proxy({}, { get: (o, k) => (k in o ? o[k] : () => {}), set: (o, k, v) => { o[k] = v; return true; } });
function element(id) { const attrs = {}, on = {}, kids = {}; return {
  id, tagName: "DIV", innerHTML: "", textContent: "", title: "", disabled: false, src: "", width: 0, height: 0,
  naturalWidth: 0, naturalHeight: 0, scrollWidth: 0, clientWidth: 0, scrollTop: 0, on, classList: classes(),
  style: { setProperty() {} }, dataset: {},
  setAttribute(k, v) { attrs[k] = String(v); }, getAttribute(k) { return k in attrs ? attrs[k] : this[k] || null; },
  addEventListener(n, f) { (on[n] = on[n] || []).push(f); },
  querySelector(s) { return kids[s] || (kids[s] = element(s)); }, querySelectorAll: () => [],
  get firstElementChild() { return this.querySelector(":first"); },
  getBoundingClientRect: () => ({ left: 0, top: 0, width: 600, height: 800 }), getContext: () => ctx2d,
  focus() {}, blur() {}, closest: () => null, setPointerCapture() {} }; }
const els = {};
const document = { getElementById: (i) => els[i] || (els[i] = element(i)), querySelectorAll: () => [],
  body: element("body"), documentElement: element("html"), activeElement: null, addEventListener() {}, hidden: false };
const innerWidth = 1280, innerHeight = 772;
function addEventListener(n, f) { (listeners[n] = listeners[n] || []).push(f); }
const location = { search: "" };
class URLSearchParams { get() { return null; } }
const localStorage = { getItem: () => null, setItem() {} };
const getComputedStyle = () => ({ getPropertyValue: () => "" });
function fetch() { return Promise.resolve({ ok: false, text: () => Promise.resolve("") }); }
class Image { constructor() { this.src = ""; } decode() { return Promise.resolve(); } }
function start(name) { return (req) => { const jobId = "j" + (++nextJob); calls.push([name, req, jobId]); return { jobId }; }; }
window.pywebview = { api: {
  listLenses: () => [{ id: "35", focalMm: 35, fNumber: 2 }, { id: "50", focalMm: 50, fNumber: 2 }],
  openImage: (p) => ({ imageId: "img-" + p, name: p + ".heic", w: 4284, h: 5712, originalUrl: "orig-" + p }),
  focusInfo: () => ({ depthM: 0.7, snapXY: null }),
  startPreview: start("startPreview"), startFullSize: start("startFullSize"),
  cancel: (j) => { calls.push(["cancel", j]); }, protect: (j) => { calls.push(["protect", j]); return { ok: true }; },
  saveFullSize: (j) => { calls.push(["save", j]); return { path: "/out.jpg" }; },
  fullSizeRegion: () => ({ error: "internal" }), revealInFinder: () => null } };
function advance(ms) { const end = clock + ms;
  for (;;) { timers.sort((a, b) => a.at - b.at); if (!timers.length || timers[0].at > end) break;
    const t = timers.shift(); clock = Math.max(clock, t.at); t.f(); }
  clock = end; }
"""
_PROBE = ("window.__p = { S, openPath, setFocus, setEdge, selectLens, startFull, doExport, openExport, onKey,"
          " pickPicture, fullMatch, lensWord };\n")
_TAIL = "whenBridge(boot);\n})();"


class Page:
    def __init__(self, ctx_class):
        assert APP.count(_TAIL) == 1
        self.ctx = ctx_class.alloc().init()
        self.run(_DOM + STRINGS + "\n" + APP.replace(_TAIL, _PROBE + _TAIL))

    def run(self, src):
        """Evaluate, then let the page's promises settle (they do when a script ends)."""
        v = self.ctx.evaluateScript_(src)
        exc = self.ctx.exception()
        assert exc is None, exc.toString()
        return v

    def get(self, expr):
        return json.loads(self.run(f"JSON.stringify({expr}) || 'null'").toString())

    def calls(self, name=None):
        return [c for c in self.get("calls") if name is None or c[0] == name]

    def open(self, path="a"):
        self.run(f"__p.openPath('{path}')")

    def focus(self, x=0.4, y=0.39):
        self.run(f"__p.setFocus({x}, {y})")

    def wait(self, ms):
        self.run(f"advance({ms})")

    def click_switch(self):
        self.run("els.edge.on.click.forEach((f) => f({ detail: 1, currentTarget: els.edge }))")

    def event(self, job, type_="done", **kw):
        base = {"jobId": job, "type": type_}
        if type_ == "done":
            base.update(imageUrl=f"url-{job}", w=4284, h=5712, scale=1, anchorM=0.7, elapsedS=2, settings={})
        self.run(f"window.bridgeEvent({json.dumps({**base, **kw})})")

    def done_last(self, name, **kw):
        job = self.calls(name)[-1][2]
        self.event(job, **kw)
        return job

    def export(self):
        self.run("__p.openExport(true)")
        self.run("__p.doExport()")

    def shot(self):
        """(kind of the picture on the table, its url, the label under it)."""
        return self.get("[__p.pickPicture().kind, __p.pickPicture().url, els.grade.innerHTML]")

    def preview_ready(self, edge=True):
        """Photo open, focused, and a held preview made with ``edge``."""
        self.open()
        if not edge:
            self.click_switch()
        self.focus()
        self.wait(400)
        return self.done_last("startPreview")

    def full_ready(self, edge=True):
        """``preview_ready``, then the automatic full size has finished too."""
        self.preview_ready(edge)
        self.wait(3000)
        return self.done_last("startFullSize")


@pytest.fixture(scope="module")
def jsc():
    objc = pytest.importorskip("objc")
    if not JSC.exists():
        pytest.skip("JavaScriptCore not available")
    objc.loadBundle("JavaScriptCore", {}, bundle_path=str(JSC))
    return objc.lookUpClass("JSContext")


@pytest.fixture
def page(jsc):
    return Page(jsc)


STALE = "Shows the previous edge lights setting."
BOTH = pytest.mark.parametrize("first", [True, False], ids=["on-then-off", "off-then-on"])


def _off(req):
    """The setting a page request asks for: the field is there only to say off."""
    assert req.get("edgeLights", False) is False
    return "edgeLights" in req


@BOTH
def test_flip_labels_the_old_picture_and_makes_a_new_preview(page, first):
    j1 = page.preview_ready(first)
    assert page.shot()[:2] == ["preview", f"url-{j1}"]
    page.click_switch()
    assert page.shot() == ["stale-edge", f"url-{j1}", STALE]
    assert page.get("els.edge.getAttribute('aria-checked')") == str(not first).lower()
    assert page.get("els.edgeval.textContent") == ("Off" if first else "On")
    page.wait(400)
    reqs = [c[1] for c in page.calls("startPreview")]
    assert [_off(r) for r in reqs] == [not first, first]
    assert page.shot()[0] == "stale-edge"                          # still labelled while it renders
    j2 = page.done_last("startPreview")
    assert page.shot()[:2] == ["preview", f"url-{j2}"]


@BOTH
def test_a_running_preview_of_the_other_setting_is_stopped_and_its_late_result_is_not_shown(page, first):
    j1 = page.preview_ready(first)
    page.focus(0.5, 0.5)
    page.wait(400)
    running = page.calls("startPreview")[-1][2]
    page.click_switch()
    assert [c[1] for c in page.calls("cancel")] == [running]
    page.event(running)                                            # it finished anyway
    assert page.shot()[1] == f"url-{j1}" and page.shot()[0].startswith("stale")
    page.wait(400)
    assert _off(page.calls("startPreview")[-1][1]) is first
    page.event(running)                                            # and speaks once more, late
    assert page.shot()[1] == f"url-{j1}"


def test_flipping_back_shows_the_held_preview_at_once_and_stops_the_other(page):
    j1 = page.preview_ready()
    page.click_switch()
    page.wait(400)
    other = page.calls("startPreview")[-1][2]
    page.click_switch()
    assert page.shot()[:2] == ["preview", f"url-{j1}"]
    assert [c[1] for c in page.calls("cancel")] == [other]
    page.event(other, "cancelled")
    page.wait(400)
    assert len(page.calls("startPreview")) == 2


@BOTH
def test_a_full_size_of_the_other_setting_is_stopped(page, first):
    page.preview_ready(first)
    page.wait(3000)
    full = page.calls("startFullSize")[-1][2]
    page.click_switch()
    assert [c[1] for c in page.calls("cancel")] == [full]
    page.event(full)                                               # finished before the cancel took
    assert page.get("__p.fullMatch()") is None
    page.wait(400)
    assert _off(page.calls("startPreview")[-1][1]) is first


@BOTH
def test_a_flip_cancels_the_countdown(page, first):
    page.preview_ready(first)
    assert page.get("__p.S.autoAt > 0")
    page.click_switch()
    page.wait(3500)
    assert not page.calls("startFullSize")                         # the new preview is not in yet
    page.done_last("startPreview")
    page.wait(3000)
    assert [_off(c[1]) for c in page.calls("startFullSize")] == [first]


def test_a_new_photo_resets_to_on(page):
    page.preview_ready(False)
    page.open("b")
    assert page.get("[__p.S.edge, els.edge.getAttribute('aria-checked'), els.edgeval.textContent]") == [True, "true", "On"]
    page.focus()
    page.wait(400)
    assert _off(page.calls("startPreview")[-1][1]) is False


def test_without_a_photo_or_focus_a_flip_starts_nothing(page):
    assert page.get("els.edge.disabled") is True
    page.open()
    assert page.get("els.edge.disabled") is False
    page.click_switch()
    page.wait(10000)
    assert not page.calls("startPreview") and not page.calls("startFullSize")
    page.focus()
    page.wait(400)
    assert _off(page.calls("startPreview")[-1][1]) is True


@BOTH
def test_a_flip_leaves_a_running_export_alone(page, first):
    page.preview_ready(first)
    page.export()
    (_, req, job), = page.calls("startFullSize")
    assert req["forExport"] is True and _off(req) is (not first)
    page.click_switch()
    page.wait(400)
    assert not page.calls("cancel") and len(page.calls("startPreview")) == 1   # queued behind the export
    page.event(job)
    assert [c[1] for c in page.calls("save")] == [job]             # it saves with the setting it started with
    assert page.get("__p.fullMatch()") is None
    assert _off(page.calls("startPreview")[-1][1]) is first


@BOTH
def test_export_after_a_flip_never_saves_the_held_full_size(page, first):
    old = page.full_ready(first)
    assert page.get("__p.fullMatch().jobId") == old
    page.done_last("startPreview")
    page.click_switch()
    assert page.shot()[0] == "stale-edge"
    page.export()                                                  # the old picture is still on the table
    assert not page.calls("save")
    (_, req, job) = page.calls("startFullSize")[-1]
    assert job != old and req["forExport"] is True and _off(req) is first
    page.event(job)
    assert [c[1] for c in page.calls("save")] == [job]


@BOTH
def test_export_after_a_flip_with_only_a_held_preview_renders_anew(page, first):
    page.preview_ready(first)
    page.click_switch()
    page.export()
    assert not page.calls("save")
    (_, req, job), = page.calls("startFullSize")
    assert req["forExport"] is True and _off(req) is first
    page.wait(400)                                                 # the preview refresh waits behind it
    page.event(job)
    assert [c[1] for c in page.calls("save")] == [job]


@BOTH
def test_export_right_after_a_flip_does_not_adopt_the_stopping_full_size(page, first):
    page.preview_ready(first)
    page.wait(3000)
    view = page.calls("startFullSize")[-1][2]
    page.click_switch()
    page.export()
    assert not page.calls("protect") and not page.calls("save")
    page.event(view, "cancelled")
    (_, req, job) = page.calls("startFullSize")[-1]
    assert job != view and req["forExport"] is True and _off(req) is first


def test_export_form_says_why_it_needs_a_new_render(page):
    page.full_ready()
    page.done_last("startPreview")
    page.run("__p.openExport(true)")
    assert "Uses the full-size render on screen" in page.get("els.xheld.innerHTML")
    page.click_switch()
    held = page.get("els.xheld.innerHTML")
    assert "This needs a new render." in held and STALE in held and "older focus point" not in held


def test_a_held_result_of_the_other_setting_is_not_claimed(page):
    page.full_ready()
    assert page.get("__p.lensWord('35')") == "Full size"
    page.click_switch()
    assert page.get("__p.lensWord('35')") == ""
    assert "ready" not in page.get("els.msg.innerHTML") and "took" not in page.get("els.msg.innerHTML")
    page.wait(400)
    assert page.get("__p.lensWord('35')") == "Rendering"


def test_a_lens_switch_does_not_count_a_held_preview_of_the_other_setting(page):
    page.preview_ready()
    page.run("__p.selectLens('50')")
    page.wait(400)
    page.done_last("startPreview")
    page.click_switch()
    page.wait(400)
    page.done_last("startPreview")                                 # 50 mm, off
    page.run("__p.selectLens('35')")                               # its held preview is from "on"
    page.wait(400)
    last = page.calls("startPreview")[-1][1]
    assert last["lensId"] == "35" and _off(last) is True


def test_off_is_kept_by_the_page_s_retries(page):
    page.preview_ready(False)
    page.wait(3000)
    job = page.calls("startFullSize")[-1][2]
    page.event(job, "error", kind="memory", suggestionPx=2496, exc="MemoryBudgetError")
    _, req, job = page.calls("startFullSize")[-1]
    assert req["size"] == 2496 and _off(req) is True
    page.event(job, "error", kind="tiled-refused", suggestionPx=None, exc="TiledRefusedError")
    _, req, job = page.calls("startFullSize")[-1]
    assert req["exact"] is True and _off(req) is True
    page.event(job, "cancelled")
    page.export()
    _, req, job = page.calls("startFullSize")[-1]
    page.event(job, "error", kind="memory", suggestionPx=2496, exc="MemoryBudgetError")
    _, req, job = page.calls("startFullSize")[-1]
    assert req["forExport"] is True and req["size"] == 2496 and _off(req) is True
    page.event(job, "error", kind="tiled-refused", suggestionPx=None, exc="TiledRefusedError")
    _, req, job = page.calls("startFullSize")[-1]
    assert req["forExport"] is True and req["exact"] is True and _off(req) is True
    page.event(job, "cancelled")
    page.focus(0.6, 0.6)
    page.wait(400)
    job = page.calls("startPreview")[-1][2]
    page.event(job, "error", kind="tiled-refused", suggestionPx=None, exc="TiledRefusedError")
    req = page.calls("startPreview")[-1][1]
    assert req["exact"] is True and _off(req) is True


def test_an_export_queued_before_a_flip_keeps_its_setting(page):
    page.preview_ready()
    page.focus(0.5, 0.5)
    page.wait(400)
    running = page.calls("startPreview")[-1][2]
    page.export()                                                  # queued until the preview has stopped
    page.click_switch()
    page.event(running, "cancelled")
    req = page.calls("startFullSize")[-1][1]
    assert req["forExport"] is True and _off(req) is False


def test_a_refused_automatic_full_size_may_be_tried_with_the_other_setting(page):
    page.preview_ready()
    page.wait(3000)
    job = page.calls("startFullSize")[-1][2]
    page.event(job, "error", kind="internal", suggestionPx=None, exc="RuntimeError")
    page.click_switch()
    page.wait(400)
    page.done_last("startPreview")
    page.wait(3000)
    assert [_off(c[1]) for c in page.calls("startFullSize")] == [False, True]


def test_the_notes_get_one_line_when_it_goes_off(page):
    page.open()
    for _ in range(3):
        page.click_switch()
    assert [n["h"] for n in page.get("__p.S.notes")] == ["Edge lights off."] * 2


def test_a_stopped_preview_is_not_shown_as_rendering_the_other_setting(page):
    page.open()
    page.focus()
    page.wait(400)
    assert page.get("__p.lensWord('35')") == "Rendering"
    page.click_switch()
    assert page.get("__p.lensWord('35')") == ""


def test_a_refused_automatic_full_size_is_not_repeated_and_is_forgotten_by_a_flip(page):
    page.preview_ready()
    page.wait(3000)
    job = page.calls("startFullSize")[-1][2]
    page.event(job, "error", kind="internal", suggestionPx=None, exc="RuntimeError")
    page.wait(10000)
    assert len(page.calls("startFullSize")) == 1
    page.run("__p.S.problem = null; __p.setEdge(true)")          # no change: nothing is forgotten
    assert page.get("__p.S.noFit") != ""
    page.click_switch()
    assert "Press F" not in page.get("els.msg.innerHTML")
    page.click_switch()                                            # back, on the held preview
    page.wait(3000)
    assert len(page.calls("startFullSize")) == 2


def test_the_refusal_still_says_press_f(page):
    page.preview_ready()
    page.wait(3000)
    job = page.calls("startFullSize")[-1][2]
    page.event(job, "cancelled")
    page.run("__p.S.noFit = __p.S.fsNoFit = ['35', __p.S.focus, true].join()")
    page.run("__p.S.prev = {}; __p.setEdge(true)")
    page.focus()
    assert "Press F" in page.get("els.msg.innerHTML")


def test_an_export_pressed_during_an_export_takes_the_new_setting(page):
    page.preview_ready()
    page.export()
    first = page.calls("startFullSize")[-1][2]
    page.click_switch()
    page.export()
    assert len(page.calls("startFullSize")) == 1
    page.event(first)
    _, req, job = page.calls("startFullSize")[-1]
    assert job != first and req["forExport"] is True and _off(req) is True


def test_no_countdown_from_a_preview_of_the_other_setting(page):
    page.preview_ready()
    page.click_switch()
    page.wait(400)
    job = page.calls("startPreview")[-1][2]
    page.run("__p.onKey({ key: 'Escape', preventDefault() {} })")
    page.event(job, "cancelled")
    page.wait(5000)
    assert not page.calls("startFullSize")
    page.run("__p.startFull('full')")                              # F: its picture gets a matching preview after it
    page.done_last("startFullSize")
    assert len(page.calls("startPreview")) == 3 and _off(page.calls("startPreview")[-1][1]) is True


def test_an_export_that_ends_just_after_a_flip_starts_one_preview(page):
    page.preview_ready()
    page.export()
    job = page.calls("startFullSize")[-1][2]
    page.click_switch()
    page.event(job)                                                # before the refresh timer
    assert len(page.calls("startPreview")) == 1
    page.wait(400)
    assert len(page.calls("startPreview")) == 2


def test_a_flip_drops_a_queued_full_size(page):
    page.open()
    page.focus()
    page.wait(400)
    job = page.calls("startPreview")[-1][2]
    page.run("__p.startFull('full')")                              # F during the preview: queued behind it
    page.click_switch()
    page.event(job, "cancelled")
    page.wait(400)
    assert not page.calls("startFullSize") and len(page.calls("startPreview")) == 2


def test_flipping_back_during_an_export_queues_nothing(page):
    j1 = page.preview_ready()
    page.export()
    job = page.calls("startFullSize")[-1][2]
    page.click_switch()
    page.wait(400)                                                 # the refresh is queued behind the export
    assert page.get("__p.S.pendingPrev") is True
    page.click_switch()                                            # back, on the held preview
    assert page.get("__p.S.pendingPrev") is False and page.shot()[:2] == ["preview", f"url-{j1}"]
    page.event(job)
    page.wait(400)
    assert len(page.calls("startPreview")) == 1


def test_flipping_back_before_the_refresh_starts_drops_it(page):
    page.preview_ready()
    page.click_switch()
    page.click_switch()
    assert page.get("__p.S.autoAt > 0")                            # the countdown comes back with the held preview
    page.wait(400)
    assert len(page.calls("startPreview")) == 1


@pytest.mark.parametrize("target,prevented", [("edge", False), ("body", True)])
def test_space_presses_the_focused_switch_and_still_pans_elsewhere(page, target, prevented):
    page.open()
    got = page.get("(() => { let p = false; __p.onKey({ key: ' ', target: { id: '%s' }, preventDefault: () => { p = true; } });"
                   " return p; })()" % target)
    assert got is prevented


def test_markup_strings_and_demo():
    assert HTML.index('id="focusblock"') < HTML.index('id="edgeblock"') < HTML.index('class="spacer"')
    assert re.search(r'<button id="edge"[^>]* role="switch" aria-checked="true"', HTML)
    for k, v in (("S-EDGE", "Edge lights"), ("S-EDGE-HINT", "Turn off if a chain, a ring or wet hair gets blurred."),
                 ("S-GRADE-STALE-EDGE", STALE), ("S-LOG-EDGE-OFF", "Edge lights off.")):
        assert f'"{k}": "{v}"' in STRINGS
    assert '$("edgeblock").classList.toggle("hidden", S.stub);' in APP


# ---- one real render each way (local, heavy)

PHOTO = REPO / "iphoneImage" / "IMG_8475.heic"      # public sample: location data stripped
PHOTO_FOCUS = (0.44, 0.60)


@pytest.mark.slow
def test_real_render_each_way_is_byte_equal_to_render_image(monkeypatch):
    if not PHOTO.exists():
        pytest.skip("sample photo absent")
    from summicron.render._artifacts import default_tensor_path
    from summicron.render.api import RenderOptions, render_image

    monkeypatch.setenv(bridge.ENGINE_ENV, "tiled")   # the CPU engine is the one comparable byte for byte
    b = bridge.RealBridge()
    got, ref = {}, {}
    try:
        o = b.openImage(str(PHOTO))
        for edge, mode in ((True, "auto"), (False, "off")):
            j = b.startPreview({"imageId": o["imageId"], "lensId": "35", "focusXY": list(PHOTO_FOCUS),
                                "edgeLights": edge})["jobId"]
            assert wait_for(lambda: any(e.get("jobId") == j and e["type"] in ("done", "error") for e in events(b)), 600)
            done = next(e for e in events(b, "done") if e["jobId"] == j)
            assert done["settings"]["edgeLights"] is edge
            got[mode] = np.asarray(Image.open(io.BytesIO(b._images.get(done["imageUrl"][5:-4]))).convert("RGB"))
    finally:
        b._close()
    for mode in ("auto", "off"):
        ref[mode] = render_image(RenderOptions(image_path=Path(PHOTO), tensor_path=default_tensor_path("35"),
                                               focus_xy=PHOTO_FOCUS, downres=2048, engine="tiled", edge_lights=mode,
                                               save=False)).output_u8
        assert np.array_equal(got[mode], ref[mode]), mode
    assert not np.array_equal(ref["auto"], ref["off"]), "the scene must show the difference"


def test_the_hint_gives_up_its_room_while_the_export_form_is_open():
    """A text guard only; the rack heights themselves are measured in the real window."""
    web = Path(__file__).resolve().parents[2] / "summicron" / "gui" / "web"
    assert "body.xopen #edgehint { display: none; }" in (web / "app.css").read_text()
    assert 'document.body.classList.toggle("xopen", S.xopen && can);' in (web / "app.js").read_text()
