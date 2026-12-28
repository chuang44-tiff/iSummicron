"""GUI engine choice: gpu where it can run, else the CPU ("tiled") engine, once more in the same job after a
failed gpu render. No mlx and no renderer: scripted pools, fake child jobs, and the page's own JavaScript."""
from __future__ import annotations

import json
import re
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
from _s36_helpers import REPO, FakePool, events, make_real, wait_for
from test_s36_gui_progress import APP, BLOCK, js  # noqa: F401  (js is a fixture)

from summicron.gui import _core, bridge, messages, worker

PAGE_NOTES = {"depth-lidar", "hdr-tone", "sdr", "engine-fast", "engine-exact", "sharpness", "reduced",
              "lens-limit", "exact-retry"}       # what addNote in app.js knows
LINES = ["Loading image: demo.heic",
         "Resolved: hdr_source=macos depth_source=lidar depth_guided=on depth_mapping=diopter tonemap=input-lut",
         "  Slab 1/2", "Done."]
UNREADABLE = {"kind": "unreadable", "suggestionPx": None, "exc": "UnreadableError"}
NO_DEPTH = {"kind": "no-depth", "suggestionPx": None, "exc": "NoDepthError"}
MEMORY = {"kind": "memory", "suggestionPx": 2048, "exc": "MemoryBudgetError"}
INTERNAL = {"kind": "internal", "suggestionPx": None, "exc": "RuntimeError"}
REFUSED = {"kind": "tiled-refused", "suggestionPx": None, "exc": "TiledRefusedError"}
DIED = {"kind": "internal", "suggestionPx": None, "exc": "WorkerDied"}


@pytest.fixture(autouse=True)
def _no_env(monkeypatch):
    monkeypatch.delenv(bridge.ENGINE_ENV, raising=False)


def err(e):
    return {"status": "error", "error": dict(e)}


class ScriptPool:
    """One entry per expected ``run``: ``(lines, outcome)``; outcome None renders, a dict is returned as is,
    a callable is called with no argument first (its dict, or None to render). Past the script: a good render."""

    def __init__(self, *script):
        self.script = list(script)
        self.reqs = []

    def run(self, req, on_line):
        self.reqs.append(dict(req))
        lines, outcome = self.script.pop(0) if self.script else (None, None)
        if lines is None:
            lines = [worker.ENGINE_LINE + "gpu", *LINES] if req["engine"] == "gpu" else LINES
        for ln in lines:
            on_line(ln)
        if callable(outcome):
            outcome = outcome()
        if outcome is not None:
            return outcome
        return FakePool(lines=[], shape=(120, 160)).run(req, on_line)

    def cancel(self):
        pass

    def close(self):
        pass


@pytest.fixture
def bridges(tmp_path, monkeypatch):
    made = []

    def make(pool, **kw):
        kw.setdefault("size", (240, 320))
        b, _, o = make_real(tmp_path, monkeypatch, pool=pool, **kw)
        made.append(b)
        return b, o["imageId"]

    yield make
    for b in made:
        b._close()


def _start(b, iid, *, full=False, **kw):
    req = {"imageId": iid, "lensId": "35", "focusXY": [0.4, 0.39], **kw}
    if full:
        return b.startFullSize({"size": "full", "forExport": False, **req})["jobId"]
    return b.startPreview(req)["jobId"]


def _end(b, jid):
    def find():
        return [e for e in events(b) if e["type"] in ("done", "error", "cancelled") and e["jobId"] == jid]
    assert wait_for(find)
    (e,) = find()
    return e


def _engines(b, jid):
    return [e.get("engine") for e in events(b, "progress") if e["jobId"] == jid]


def _changes(seq):
    return [v for i, v in enumerate(seq) if i == 0 or v != seq[i - 1]]


def _notes(b, jid):
    return [e["code"] for e in events(b, "note") if e["jobId"] == jid]


# ---- the child

def _child(monkeypatch, tmp_path, wish, check):
    from summicron.render import _engine_gpu, api

    seen = {"lines": [], "checked": 0}

    def availability():
        seen["checked"] += 1
        return check()

    def render(opts, on_progress, cancel):
        seen["engine"] = opts.engine
        on_progress("Loading image: demo.heic")
        raise api.CancelledError()

    monkeypatch.setattr(_engine_gpu, "availability", availability)
    monkeypatch.setattr(api, "render_image", render)
    worker.render_job({"image_path": str(tmp_path / "x.heic"), "lens_id": "35", "focus_xy": [0.4, 0.4],
                       "downres": 2048, "engine": wish, "out_png": str(tmp_path / "o.png")},
                      seen["lines"].append, threading.Event())
    return seen


def _raise(exc):
    def check():
        raise exc
    return check


@pytest.mark.parametrize("check,line,engine", [
    (lambda: None, "@engine:gpu", "gpu"),
    (lambda: "mlx is not importable", "@engine:tiled:no-mlx", "tiled"),
    (lambda: "no Metal GPU device", "@engine:tiled:no-metal", "tiled"),
    (lambda: "something else", "@engine:tiled:no-metal", "tiled"),
    (_raise(ImportError("x")), "@engine:tiled:no-mlx", "tiled"),
    (_raise(RuntimeError("x")), "@engine:tiled:no-metal", "tiled"),
])
def test_the_child_resolves_a_gpu_wish_and_says_so_first(monkeypatch, tmp_path, check, line, engine):
    seen = _child(monkeypatch, tmp_path, "gpu", check)
    assert seen["lines"] == [line, "Loading image: demo.heic"]
    assert seen["engine"] == engine and seen["checked"] == 1


@pytest.mark.parametrize("wish", ["tiled", "reference"])
def test_the_child_keeps_another_wish_and_checks_nothing(monkeypatch, tmp_path, wish):
    seen = _child(monkeypatch, tmp_path, wish, lambda: None)
    assert seen["lines"] == ["Loading image: demo.heic"] and seen["engine"] == wish and seen["checked"] == 0


def test_the_parent_never_imports_mlx(tmp_path):
    """A stand-in ``mlx`` package records who imports it: the spawned child does, the parent never."""
    pkg = tmp_path / "stub" / "mlx"
    pkg.mkdir(parents=True)
    log = tmp_path / "importers.txt"
    (pkg / "__init__.py").write_text(
        f"import os\nwith open({str(log)!r}, 'a') as fh:\n    fh.write(str(os.getpid()) + '\\n')\n")
    (pkg / "core.py").write_text("class metal:\n    @staticmethod\n    def is_available():\n        return False\n")
    code = f"""
import os, sys, pytest
sys.path[:0] = [{str(tmp_path / 'stub')!r}, {str(REPO)!r}, {str(REPO / 'tests' / 'unit')!r}]
from pathlib import Path
from _s36_helpers import events, make_real, wait_for
from summicron.gui.worker import RenderPool

if __name__ == "__main__":
    mp = pytest.MonkeyPatch()
    b, _, o = make_real(Path({str(tmp_path)!r}), mp, pool=RenderPool(job_fn="_s54_jobs:resolves"))
    b.startPreview({{"imageId": o["imageId"], "lensId": "35", "focusXY": [0.4, 0.4]}})
    assert wait_for(lambda: events(b, "done") or events(b, "error"), 120), events(b)
    s = events(b, "done")[0]["settings"]
    assert (s["engine"], s["engineReason"]) == ("tiled", "no-metal"), s
    bad = [m for m in sys.modules if m.split(".")[0] == "mlx" or m.endswith(("_engine_gpu", "_layers_mlx"))]
    assert not bad, bad
    b._close()
    print("PARENT", os.getpid())
"""
    script = tmp_path / "parent.py"
    script.write_text(code)
    r = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, r.stdout + r.stderr
    parent = re.search(r"PARENT (\d+)", r.stdout).group(1)
    importers = log.read_text().split()
    assert importers and parent not in importers


# ---- one gpu render

def test_a_gpu_render(bridges):
    pool = ScriptPool()
    b, iid = bridges(pool)
    jid = _start(b, iid)
    d = _end(b, jid)
    assert [r["engine"] for r in pool.reqs] == ["gpu"]
    assert d["settings"]["engine"] == "gpu" and "engineReason" not in d["settings"] and d["unmapped"] == 0
    first = events(b, "progress")[0]
    assert (first["stage"], first["engine"]) == ("read-photo", "gpu") and set(_engines(b, jid)) == {"gpu"}
    assert [p["stage"] for p in events(b, "progress")].count("read-photo") == 1
    assert _notes(b, jid) == ["engine-fast", "depth-lidar", "hdr-tone"]
    assert "@engine" not in repr(events(b))


@pytest.mark.parametrize("reason", ["no-mlx", "no-metal"])
def test_the_cpu_stands_in_when_the_child_cannot_use_the_gpu(bridges, reason):
    pool = ScriptPool(([f"@engine:tiled:{reason}", *LINES], None))
    b, iid = bridges(pool)
    jid = _start(b, iid)
    d = _end(b, jid)
    assert len(pool.reqs) == 1 and set(_engines(b, jid)) == {"tiled"}
    assert (d["settings"]["engine"], d["settings"]["engineReason"], d["unmapped"]) == ("tiled", reason, 0)
    assert "engine-fast" in _notes(b, jid)


def test_only_the_two_known_reasons_are_taken_from_the_child(bridges):
    pool = ScriptPool((["@engine:tiled:/some/text: more", *LINES], None))
    b, iid = bridges(pool)
    assert _end(b, _start(b, iid))["settings"]["engineReason"] == "no-metal"


def test_an_error_of_a_job_the_child_put_on_the_cpu_is_not_tried_again(bridges):
    pool = ScriptPool((["@engine:tiled:no-mlx"], err(INTERNAL)))
    b, iid = bridges(pool)
    assert _end(b, _start(b, iid))["type"] == "error" and len(pool.reqs) == 1


# ---- the second try

@pytest.mark.parametrize("failure,reason", [
    (INTERNAL, "gpu-error"), (REFUSED, "gpu-error"), (MEMORY, "memory"), (DIED, "gpu-died"), (None, "gpu-error")])
def test_a_failed_gpu_render_is_done_again_on_the_cpu_at_the_same_size(bridges, failure, reason):
    outcome = err(failure) if failure else (lambda: "not a dict")
    pool = ScriptPool(([worker.ENGINE_LINE + "gpu", *LINES], outcome))
    b, iid = bridges(pool)
    jid = _start(b, iid)
    d = _end(b, jid)
    assert d["type"] == "done" and (d["settings"]["engine"], d["settings"]["engineReason"]) == ("tiled", reason)
    first, second = pool.reqs
    assert (first["engine"], second["engine"]) == ("gpu", "tiled")
    assert {k: v for k, v in first.items() if k != "engine"} == {k: v for k, v in second.items() if k != "engine"}
    assert _changes(_engines(b, jid)) == ["gpu", "tiled"]
    assert _notes(b, jid) == ["engine-fast", "depth-lidar", "hdr-tone"]      # each once
    assert set(_notes(b, jid)) <= PAGE_NOTES and not events(b, "error")


@pytest.mark.parametrize("lens,size,px", [("35", "full", 320), ("35", 2048, 320), ("petzval85", "full", 2048)])
def test_both_tries_have_the_same_size(bridges, lens, size, px):
    pool = ScriptPool(([worker.ENGINE_LINE + "gpu"], err(MEMORY)))
    b, iid = bridges(pool, size=(3000, 4000) if lens != "35" else (240, 320))
    jid = b.startFullSize({"imageId": iid, "lensId": lens, "focusXY": [0.4, 0.4], "size": size,
                           "forExport": False})["jobId"]
    assert _end(b, jid)["type"] == "done"
    a, c = pool.reqs
    assert a["downres"] == c["downres"] and (a["downres"] or 320) == px


def test_a_death_before_the_engine_line_still_shows_the_gpu_then_the_cpu(bridges):
    pool = ScriptPool(([], err(DIED)))
    b, iid = bridges(pool)
    jid = _start(b, iid)
    d = _end(b, jid)
    assert d["settings"]["engineReason"] == "gpu-died" and _changes(_engines(b, jid)) == ["gpu", "tiled"]


@pytest.mark.parametrize("failure", [UNREADABLE, NO_DEPTH])
def test_a_problem_with_the_photo_is_not_tried_again(bridges, failure):
    pool = ScriptPool(([worker.ENGINE_LINE + "gpu"], err(failure)))
    b, iid = bridges(pool)
    e = _end(b, _start(b, iid))
    assert (e["type"], e["kind"], len(pool.reqs)) == ("error", failure["kind"], 1)
    _end(b, _start(b, iid))
    assert pool.reqs[1]["engine"] == "gpu"


@pytest.mark.parametrize("first,second", [(INTERNAL, MEMORY), (MEMORY, INTERNAL), (DIED, REFUSED)])
def test_both_tries_failing_reports_the_cpu_error(bridges, first, second):
    pool = ScriptPool(([worker.ENGINE_LINE + "gpu"], err(first)), ([], err(second)))
    b, iid = bridges(pool)
    e = _end(b, _start(b, iid))
    assert (e["type"], e["kind"], e["exc"], len(pool.reqs)) == ("error", second["kind"], second["exc"], 2)
    assert len(events(b, "error")) == 1


@pytest.mark.parametrize("failure,cpu_fails,next_engine,next_reason", [
    (DIED, False, "tiled", "gpu-died"), (DIED, True, "tiled", "gpu-died"),
    (INTERNAL, False, "tiled", "gpu-error"), (INTERNAL, True, "gpu", None),
    (MEMORY, False, "gpu", None), (MEMORY, True, "gpu", None),
])
def test_what_the_session_remembers(bridges, failure, cpu_fails, next_engine, next_reason):
    pool = ScriptPool(([worker.ENGINE_LINE + "gpu"], err(failure)), ([], err(INTERNAL) if cpu_fails else None))
    b, iid = bridges(pool)
    _end(b, _start(b, iid))
    jid = _start(b, iid)
    d = _end(b, jid)
    assert pool.reqs[-1]["engine"] == next_engine and len(pool.reqs) == 3
    assert (d["settings"]["engine"], d["settings"].get("engineReason")) == (next_engine, next_reason)
    assert set(_engines(b, jid)) == {next_engine}


# ---- cancel

@pytest.mark.parametrize("failure", [INTERNAL, DIED, MEMORY, UNREADABLE])
def test_a_cancel_between_the_tries_stays_a_cancel(bridges, failure):
    box = {}

    def cancel_then_fail():
        assert wait_for(lambda: "jid" in box)
        box["b"].cancel(box["jid"])
        return err(failure)

    pool = ScriptPool(([worker.ENGINE_LINE + "gpu"], cancel_then_fail))
    b, iid = bridges(pool)
    box["b"] = b
    box["jid"] = _start(b, iid)
    assert _end(b, box["jid"])["type"] == "cancelled" and len(pool.reqs) == 1 and not events(b, "error")
    _end(b, _start(b, iid))
    # a child that really died is remembered even so; nothing else is
    assert pool.reqs[1]["engine"] == ("tiled" if failure is DIED else "gpu")


def test_a_cancel_while_the_cpu_child_dies_is_a_cancel(bridges):
    box = {}

    def cancel_then_die():
        assert wait_for(lambda: "jid" in box)
        box["b"].cancel(box["jid"])
        return err(DIED)

    pool = ScriptPool(([worker.ENGINE_LINE + "gpu"], err(INTERNAL)), ([], cancel_then_die))
    b, iid = bridges(pool)
    box["b"] = b
    box["jid"] = _start(b, iid)
    assert _end(b, box["jid"])["type"] == "cancelled" and not events(b, "error")
    _end(b, _start(b, iid))
    assert pool.reqs[-1]["engine"] == "gpu"     # the CPU did not succeed, so the gpu is not blamed


def test_the_second_try_can_be_cancelled(bridges):
    hold = threading.Event()

    class Pool(FakePool):
        def run(self, req, on_line):
            if req["engine"] == "gpu":
                self.reqs.append(dict(req))
                return err(INTERNAL)
            return super().run(req, on_line)

    pool = Pool(hold=hold, shape=(240, 320))
    b, iid = bridges(pool)
    jid = _start(b, iid)
    assert wait_for(lambda: len(pool.reqs) == 2)
    b.cancel(jid)
    assert _end(b, jid)["type"] == "cancelled" and pool.cancels >= 1
    hold.set()


# ---- forced CPU, exact jobs, the tiled preflight

def test_the_environment_variable_forces_the_cpu(bridges, monkeypatch):
    pool = ScriptPool(([], err(INTERNAL)))
    b, iid = bridges(pool)
    monkeypatch.setenv(bridge.ENGINE_ENV, "tiled")
    assert bridge.ENGINE_ENV.endswith("_GUI_ENGINE")
    e = _end(b, _start(b, iid))
    assert e["type"] == "error" and [r["engine"] for r in pool.reqs] == ["tiled"]
    jid = _start(b, iid)
    d = _end(b, jid)
    assert (d["settings"]["engine"], d["settings"]["engineReason"]) == ("tiled", "forced")
    assert _engines(b, jid)[0] == "tiled" and "engine-fast" in _notes(b, jid)


@pytest.mark.parametrize("value", ["gpu", "reference", "cpu", "", "Tiled"])
def test_any_other_value_is_ignored(bridges, monkeypatch, value):
    monkeypatch.setenv(bridge.ENGINE_ENV, value)
    pool = ScriptPool()
    b, iid = bridges(pool)
    _end(b, _start(b, iid))
    assert pool.reqs[0]["engine"] == "gpu"


@pytest.mark.parametrize("forced", [False, True])
def test_an_exact_job_is_as_before(bridges, monkeypatch, forced):
    if forced:
        monkeypatch.setenv(bridge.ENGINE_ENV, "tiled")
    pool = ScriptPool(([], err(INTERNAL)))
    b, iid = bridges(pool)
    jid = _start(b, iid, exact=True)
    assert _end(b, jid)["type"] == "error" and [r["engine"] for r in pool.reqs] == ["reference"]
    assert _engines(b, jid)[0] == "reference" and _notes(b, jid) == ["engine-exact"]
    jid = _start(b, iid, exact=True)
    d = _end(b, jid)
    assert d["settings"]["engine"] == "reference" and "engineReason" not in d["settings"]


def test_an_exact_job_still_reports_an_error_that_crosses_a_cancel(bridges):
    box = {}

    def cancel_then_fail():
        assert wait_for(lambda: "jid" in box)
        box["b"].cancel(box["jid"])
        return err(INTERNAL)

    pool = ScriptPool(([], cancel_then_fail))
    b, iid = bridges(pool)
    box["b"] = b
    box["jid"] = _start(b, iid, exact=True)
    assert _end(b, box["jid"])["type"] == "error"


def test_a_refusing_lens_never_reaches_the_gpu(bridges, monkeypatch):
    monkeypatch.setattr(_core, "tiled_refused", lambda lens: True)
    pool = ScriptPool()
    b, iid = bridges(pool)
    assert _end(b, _start(b, iid))["kind"] == "tiled-refused" and not pool.reqs


# ---- the first progress event waits for the engine

def test_no_progress_event_before_the_engine_is_known(bridges, monkeypatch):
    monkeypatch.setattr(bridge, "HEARTBEAT_S", 0.02)
    gate = threading.Event()

    class Pool(ScriptPool):
        def run(self, req, on_line):
            self.reqs.append(dict(req))
            gate.wait(10)
            on_line("@engine:tiled:no-metal")
            time.sleep(0.2)                  # beats after the line
            return FakePool(lines=[], shape=(240, 320)).run(req, on_line)

    b, iid = bridges(Pool())
    jid = _start(b, iid)
    time.sleep(0.3)
    assert not events(b, "progress")
    gate.set()
    _end(b, jid)
    assert set(_engines(b, jid)) == {"tiled"} and len(_engines(b, jid)) > 2


def test_a_renderer_line_without_an_engine_line_releases_the_progress(bridges):
    pool = ScriptPool((["  Slab 1/2"], None))
    b, iid = bridges(pool)
    jid = _start(b, iid)
    _end(b, jid)
    assert [(e["stage"], e["engine"]) for e in events(b, "progress")] == [("read-photo", "gpu"), ("blur", "gpu")]


def test_engine_notes():
    assert [messages.engine_note(e)["code"] for e in ("gpu", "tiled", "reference")] == \
        ["engine-fast", "engine-fast", "engine-exact"]


# ---- a real pool: the child is really killed

@pytest.mark.parametrize("job", ["dies_in_the_render", "dies_before_the_engine_line"])
def test_a_dead_render_child_is_replaced_and_the_cpu_finishes(bridges, job):
    pool = worker.RenderPool(job_fn=f"_s54_jobs:{job}")
    b, iid = bridges(pool)
    pid = pool.pid
    jid = _start(b, iid)
    assert wait_for(lambda: events(b, "done") or events(b, "error"), 120)
    d = _end(b, jid)
    assert d["type"] == "done" and d["settings"]["engineReason"] == "gpu-died" and pool.pid != pid
    assert _changes(_engines(b, jid)) == ["gpu", "tiled"]
    assert bridge.decode_png(b._images.get(d["imageUrl"][5:-4])).shape == (6, 8, 3)
    assert not list(b._tmp.glob("*.part"))
    jid = _start(b, iid)
    assert wait_for(lambda: len(events(b, "done")) == 2, 120)
    assert set(_engines(b, jid)) == {"tiled"}


# ---- the page

def test_learned_times_are_per_engine(js):  # noqa: F811
    got = js("""[PROG.runKey('preview'), PROG.runKey('preview', null, null), PROG.runKey('preview', null, 'gpu'),
        PROG.runKey('full', 'auto', 'tiled'), PROG.runKey('export', 4096, 'gpu'),
        PROG.expectedFor({}, 'preview:gpu'), PROG.expectedFor({}, 'full:4096:tiled'),
        PROG.expectedFor({'preview:gpu': 4, 'preview:tiled': 7}, 'preview:tiled')]""")
    assert got == ["preview", "preview", "preview:gpu", "full:full:tiled", "export:4096:gpu", 9, 60, 7]


def test_note_engine(js):  # noqa: F811
    got = js("""(() => { const st = {'preview:gpu': 4, 'preview:tiled': 7}, out = [];
      const r = {key: 'preview', exp: 9, frac: 0.3, t0: 5};
      let last = PROG.noteEngine(r, st, 'gpu', null); out.push([r.key, r.exp, !!r.mixed, last]);
      r.exp = 5; last = PROG.noteEngine(r, st, 'gpu', last); out.push([r.key, r.exp, !!r.mixed, last]);
      last = PROG.noteEngine(r, st, 'tiled', last); out.push([r.key, r.exp, !!r.mixed, last]);
      out.push([r.frac, r.t0]);
      const w = {key: 'full:4096:gpu', exp: 3};                 // a wrong guess is not a change within the run
      PROG.noteEngine(w, st, 'tiled', 'gpu'); out.push([w.key, w.exp, !!w.mixed]);
      const x = {key: 'export:full', exp: 60};
      out.push([PROG.noteEngine(x, st, 'reference', 'gpu'), x.key]);
      const n = PROG.inherit({t0: 9}, r); out.push([!!n.engine, !!n.mixed, n.key]);
      return out; })()""")
    assert got == [["preview:gpu", 4, False, "gpu"], ["preview:gpu", 5, False, "gpu"],
                   ["preview:tiled", 7, True, "tiled"], [0.3, 5], ["full:4096:tiled", 60, False],
                   ["gpu", "export:full:reference"], [False, False, "preview:tiled"]]


def _page(js, steps):  # noqa: F811
    """The page's own stampRun, handleEvent and onDone over the real progress block."""
    def cut(a, b):
        return APP[APP.index(a):APP.index(b)]
    code = (cut("function stampRun(", "const runSecs") +
            cut("async function onDone", "/* --- open --- */").replace("window.bridgeEvent", "var unused"))
    stubs = """
    const now = () => 0, setTimeout = () => 0, runSecs = () => 0, updateAll = () => {}, updateStatus = () => {},
          updateRail = () => {}, placeMark = () => {}, showPicture = () => {}, drawAll = () => {},
          stepLog = () => {}, logLine = () => {}, fmt = () => "", scheduleAuto = () => {};
    const S = { learned: {}, engine: null, ended: new Set(), prev: {}, full: {}, retried: {} };
    let jobs = 0;
    const start = (exact) => { const j = 'j' + (++jobs);
      S.run = stampRun({ kind: 'preview', jobId: j, t0: 0, exact: !!exact, focus: [0, 0], lensId: '35' }); return S.run; };
    const progress = (engine) => handleEvent(Object.assign({ type: 'progress', jobId: S.run.jobId, stage: 'prepare' },
                                                           engine ? { engine } : {}));
    const done = (engine, s) => handleEvent({ type: 'done', jobId: S.run.jobId, kind: 'preview', elapsedS: s,
                                              settings: engine ? { engine } : {} });
    """
    return js("(() => {" + stubs + code + steps + "})()")


def test_the_page_keeps_times_per_engine_and_a_fallback_teaches_nothing(js):  # noqa: F811
    got = _page(js, """
      const out = [];
      let r = start(); out.push(r.key); progress('gpu'); out.push(r.key); done('gpu', 5);
      r = start(); out.push([r.key, r.exp]);                              // the guess is the last engine seen
      progress('gpu'); progress('tiled'); done('tiled', 30);              // the CPU took over
      out.push(Object.assign({}, S.learned));
      r = start(); out.push([r.key, r.exp]); progress('tiled'); done('tiled', 7);
      out.push(Object.assign({}, S.learned));
      r = start(true); out.push(r.key); progress('reference'); done('reference', 20);
      out.push([start().key, S.learned['preview:reference']]);
      return out;""")
    assert got[:4] == ["preview", "preview:gpu", ["preview:gpu", 5], {"preview:gpu": 5}]
    assert got[4] == ["preview:tiled", 9]
    assert got[5] == {"preview:gpu": 5, "preview:tiled": 7}
    assert got[6] == "preview" and got[7] == ["preview:tiled", 20]


def test_a_memory_retry_is_a_run_of_its_own_for_engine_changes(js):  # noqa: F811
    """The first job fell back and was refused; the page's retry renders once, so its time is learned."""
    got = _page(js, """
      const was = start(); progress('gpu'); progress('tiled');
      S.run = PROG.inherit(stampRun({ kind: 'preview', jobId: 'r2', t0: 0, focus: [0, 0], lensId: '35' }), was);
      progress('gpu'); done('gpu', 12); return [S.learned, S.run === null];""")
    assert got[0] == {"preview:gpu": 12}


def test_the_done_record_alone_names_the_engine(js):  # noqa: F811
    got = _page(js, "start(); progress(); done('gpu', 5); start(); progress(); done(null, 6); return S.learned;")
    assert got == {"preview:gpu": 6}


def test_the_page_knows_every_note_the_bridge_can_send():
    known = re.search(r"const known = \[(.*?)\];", APP).group(1)
    assert set(re.findall(r'"([\w-]+)"', known)) | {"reduced", "lens-limit", "exact-retry"} == PAGE_NOTES


# ---- the CPU wording, the time shown per lens, and a lens switch during a render

WORDS = {
    "S-PREVIEW-TOOK": "Preview took {s} s", "S-PREVIEW-TOOK-CPU": "Preview took {s} s, on the CPU",
    "S-FS-READY": "Full size ready, {s} s. Zoom in to see the blur.",
    "S-FS-READY-CPU": "Full size ready, {s} s, on the CPU. Zoom in to see the blur.",
    "S-FS-READY-REDUCED": "{px} px render in {s} s. Zoom in to see the blur.",
    "S-FS-READY-REDUCED-CPU": "{px} px render in {s} s, on the CPU. Zoom in to see the blur.",
    "S-FS-TOOK": "Full size in {s} s", "S-FS-TOOK-CPU": "Full size in {s} s, on the CPU",
    "S-FS-TOOK-REDUCED": "{px} px render in {s} s", "S-FS-TOOK-REDUCED-CPU": "{px} px render in {s} s, on the CPU",
    "S-LOG-CPU-NOMLX": "The GPU could not be used: a needed component is missing. Used the CPU.",
    "S-LOG-CPU-NOMETAL": "The GPU could not be used: this Mac has no supported GPU. Used the CPU.",
    "S-LOG-CPU-MEMORY": "The GPU could not be used: not enough memory. Used the CPU.",
    "S-LOG-CPU-FAILED": "The GPU render failed. Used the CPU.",
    "S-LOG-CPU-FORCED": "Set to use the CPU.",
}


def test_the_cpu_sentences(js):  # noqa: F811
    assert js(f"{list(WORDS)}.map((k) => window.STR[k])") == list(WORDS.values())


_PAGE_STUBS = """
var said = [], cancels = [], starts = [], jobs = 0, clock = 1000, timers = [], tid = 0;   // not 0: stopReq is a time
const now = () => clock;
const setTimeout = (f, ms) => { timers.push({ id: ++tid, f, at: clock + (ms || 0) }); return tid; };
const clearTimeout = (id) => { timers = timers.filter((t) => t.id !== id); };
const tick = (ms) => { const end = clock + ms; for (;;) { timers.sort((a, b) => a.at - b.at || a.id - b.id);
  if (!timers.length || timers[0].at > end) break; const t = timers.shift(); clock = t.at; t.f(); } clock = end; };
const updateRail = () => {}, updateStatus = () => {}, updateZoomUI = () => {}, updateExport = () => {},
      placeMark = () => {}, showPicture = () => {}, drawAll = () => {}, userAction = () => {}, clampXsize = () => {},
      stepLog = () => {}, logLine = (h) => said.push(h), fmt = (id) => id, secs = String, esc = (s) => s,
      memMax = () => 0, loadImg = () => null, lensById = () => true, LIM = { memoryReduced: () => false };
const then = (v) => ({ then: (f) => { f(v); return { catch: () => {} }; } });
const B = {
  startPreview: (p) => { const jobId = 'j' + (++jobs); starts.push(['preview', p.lensId, jobId]); return then({ jobId }); },
  startFullSize: (p) => { const jobId = 'j' + (++jobs);
    starts.push([p.forExport ? 'export' : 'full', p.lensId, jobId]); return then({ jobId }); },
  cancel: (id) => { cancels.push(id); return { catch: () => {} }; },
};
const S = { photo: { imageId: 'a' }, lensId: 'A', focus: [0.4, 0.4], fmode: 'auto', noFit: '', autoOff: false,
  learned: {}, engine: null, cpuSaid: new Set(), tookN: 0, ended: new Set(), retried: {}, prev: {}, full: {},
  run: null, pendingPrev: false, pendingFull: null, pvTimer: 0, autoTimer: 0, autoAt: 0 };
const done = (s, settings, more) => handleEvent(Object.assign(
  { type: 'done', jobId: S.run.jobId, kind: S.run.kind === 'preview' ? 'preview' : 'fullsize', elapsedS: s,
    imageUrl: 'u', w: 400, h: 300, scale: 1, settings: settings || {} }, more || {}));
const stopped = () => handleEvent({ type: 'cancelled', jobId: S.run.jobId });
const held = (lens) => { S.prev[lens] = { focus: S.focus.slice(), url: 'u' }; };
const state = () => ({ run: S.run && [S.run.kind, S.run.lensId, !!S.run.stopReq], cancels, said, starts,
  auto: S.autoAt > 0, autoOff: S.autoOff, noFit: S.noFit, pendingPrev: S.pendingPrev,
  pendingFull: !!S.pendingFull, status: S.run ? null : baseMessage().h });
"""


@pytest.fixture
def page():
    """The page's own lens switch, scheduling, event handling and status sentence. Each step is its own
    evaluation, so an awaited onDone has finished before the next one."""
    objc = pytest.importorskip("objc")
    jsc = Path("/System/Library/Frameworks/JavaScriptCore.framework")
    if not jsc.exists():
        pytest.skip("JavaScriptCore not available")
    objc.loadBundle("JavaScriptCore", {}, bundle_path=str(jsc))
    JSContext = objc.lookUpClass("JSContext")

    def cut(a, b):
        return APP[APP.index(a):APP.index(b)]

    def run(*steps):
        ctx = JSContext.alloc().init()

        def ev(src):
            v = ctx.evaluateScript_(src)
            assert ctx.exception() is None, ctx.exception().toString()
            return v
        strings = (Path(REPO) / "summicron" / "gui" / "web" / "strings.js").read_text()
        ev("\n".join(["var window = {};", strings, BLOCK, re.search(r"^const eq = .*?$", APP, re.M).group(0),
                      re.search(r"^const fullMatch = .*?$", APP, re.M).group(0),
                      re.search(r"^function sr\(\) .*?$", APP, re.M).group(0), _PAGE_STUBS,
                      cut("function stampRun(", "const runSecs"), "const runSecs = () => 0;",
                      cut("function messageHtml()", "function gradeHtml()"),
                      cut("function startExportJob(x, prev) {", "function cancelExport()"),
                      cut("function selectLens(id) {", "/* --- open --- */")]))
        out = []
        for step in steps:
            ev(step)
            out.append(json.loads(ev("JSON.stringify(state())").toString()))
        return out
    return run


def _finish(kind, reason=None, engine="tiled", reduced=None, s=5):
    settings = {"engine": engine, **({"engineReason": reason} if reason else {})} if engine else {}
    start = "startPreviewNow()" if kind == "preview" else "startFullNow('full')"
    # the automatic follow-up renders are not wanted here: manual full size, and the preview is already held
    return f"S.fmode = 'manual'; {start}; done({s}, {json.dumps(settings)}, {json.dumps({'reducedBy': reduced})})"


@pytest.mark.parametrize("reason,line", [
    ("no-mlx", "S-LOG-CPU-NOMLX"), ("no-metal", "S-LOG-CPU-NOMETAL"), ("memory", "S-LOG-CPU-MEMORY"),
    ("gpu-error", "S-LOG-CPU-FAILED"), ("gpu-died", "S-LOG-CPU-FAILED"), ("forced", "S-LOG-CPU-FORCED")])
def test_each_reason_has_its_line(page, reason, line):
    (got,) = page(_finish("preview", reason))
    assert got["said"] == [line] and got["status"] == "S-PREVIEW-TOOK-CPU"


def test_full_and_reduced_on_the_cpu(page):
    full, reduced = page("held('A'); " + _finish("full", "forced"), _finish("full", "forced", reduced="guard"))
    assert full["status"] == "S-FS-READY-CPU" and full["said"] == ["S-LOG-CPU-FORCED", "S-FS-TOOK-CPU"]
    assert reduced["status"] == "S-FS-READY-REDUCED-CPU" and reduced["said"][2:] == ["S-FS-TOOK-REDUCED-CPU"]


def test_a_reason_is_said_once_a_session(page):
    got = page(_finish("preview", "gpu-error"), _finish("preview", "gpu-died"), _finish("full", "gpu-died"),
               _finish("preview", "memory"), _finish("preview", "memory", s=0))
    assert got[-1]["said"] == ["S-LOG-CPU-FAILED", "S-FS-TOOK-CPU", "S-LOG-CPU-MEMORY"]
    assert got[-1]["status"] == "S-PREVIEW-TOOK-CPU"


@pytest.mark.parametrize("engine,reason", [
    ("gpu", None), (None, None), ("reference", None), ("tiled", None), ("gpu", "memory"), ("reference", "forced")])
def test_gpu_demo_and_exact_show_nothing_extra(page, engine, reason):
    got = page(_finish("preview", reason, engine), _finish("full", reason, engine),
               _finish("full", reason, engine, reduced="guard"))
    assert [g["status"] for g in got] == ["S-PREVIEW-TOOK", "S-FS-READY", "S-FS-READY-REDUCED"]
    assert got[-1]["said"] == ["S-FS-TOOK", "S-FS-TOOK-REDUCED"]


def test_the_time_shown_belongs_to_the_lens_and_focus_on_screen(page):
    show = "S.fmode = 'manual'; "
    got = page(show + _finish("preview", "forced"), "held('B'); selectLens('B')",
               _finish("full", engine="gpu"), "selectLens('A')", "selectLens('B')",
               "S.focus = [0.7, 0.7]", "S.focus = [0.4, 0.4]")
    assert [g["status"] for g in got] == ["S-PREVIEW-TOOK-CPU", "", "S-FS-READY", "S-PREVIEW-TOOK-CPU",
                                          "S-FS-READY", "", "S-FS-READY"]


def test_the_newer_of_preview_and_full_is_shown(page):
    got = page("held('A'); " + _finish("full", engine="gpu"), _finish("preview", "forced"),
               _finish("full", engine="gpu"))
    assert [g["status"] for g in got] == ["S-FS-READY", "S-PREVIEW-TOOK-CPU", "S-FS-READY"]


# ---- a render of another lens

_FULL_ON_A = "held('A'); held('B'); startFull('auto')"       # j1: a full size of lens A


def test_switching_to_a_held_lens_stops_the_other_lens_render(page):
    a, b, c, d = page(_FULL_ON_A, "selectLens('B')", "stopped()", "tick(3000)")
    assert a["run"] == ["full", "A", False] and a["cancels"] == []
    assert b["run"] == ["full", "A", True] and b["cancels"] == ["j1"]
    assert c["run"] is None and c["auto"] and not c["autoOff"] and c["noFit"] == ""
    assert d["run"] == ["full", "B", False] and d["cancels"] == ["j1"]


def test_a_preview_of_another_lens_is_stopped_too(page):
    got = page("held('B'); startPreviewNow()", "selectLens('B')", "stopped()")
    assert got[1]["cancels"] == ["j1"] and got[2]["run"] is None and got[2]["auto"]
    assert [s[0] for s in got[2]["starts"]] == ["preview"]


def test_an_export_is_never_stopped(page):
    got = page("held('A'); held('B'); startExportJob({ row: {}, size: 'full', lensId: 'A', focus: S.focus })",
               "selectLens('B')", "selectLens('A')", "selectLens('C')", "tick(10)")
    assert all(g["cancels"] == [] and g["run"] == ["export", "A", False] for g in got)


def test_quick_back_to_the_rendering_lens_leaves_it_running(page):
    # B holds nothing: its preview waits on a timer, and A is selected again before it fires
    got = page("held('A'); startFull('auto')", "S.pvTimer = 0; selectLens('B'); selectLens('A')", "tick(10)")
    assert got[-1]["run"] == ["full", "A", False] and got[-1]["cancels"] == []
    assert len(got[-1]["starts"]) == 1 and not got[-1]["pendingPrev"]


def test_quick_back_to_a_lens_whose_preview_is_running_leaves_it_running(page):
    got = page("startPreviewNow()", "selectLens('B'); selectLens('A')", "tick(10)")
    assert got[-1]["run"] == ["preview", "A", False] and got[-1]["cancels"] == [] and len(got[-1]["starts"]) == 1


def test_back_after_the_stop_was_asked_renders_again(page):
    got = page(_FULL_ON_A, "selectLens('B')", "selectLens('A')", "stopped()", "tick(3000)")
    assert got[2]["run"] == ["full", "A", True] and got[3]["auto"]
    assert got[4]["run"] == ["full", "A", False] and got[4]["cancels"] == ["j1"]


@pytest.mark.parametrize("second", ["B", "A"])
def test_a_preview_queued_by_an_earlier_switch_does_not_start(page, second):
    # C holds nothing, so switching to it stops A and queues C's preview; then a lens that holds one is picked
    got = page(_FULL_ON_A, "selectLens('C'); tick(10)", f"selectLens('{second}')", "stopped()")
    assert got[1]["pendingPrev"] and not got[2]["pendingPrev"]
    assert got[3]["run"] is None and got[3]["auto"] and len(got[3]["starts"]) == 1


def test_a_full_size_queued_before_the_switch_does_not_start(page):
    got = page("held('A'); held('B'); startPreviewNow(); startFull('full')", "selectLens('B')", "stopped()")
    assert got[0]["pendingFull"] and not got[1]["pendingFull"]
    assert got[2]["run"] is None and got[2]["auto"] and len(got[2]["starts"]) == 1


def test_switching_to_a_lens_without_a_preview_is_as_before(page):
    got = page("held('A'); startFull('auto')", "selectLens('B'); tick(10)", "stopped()")
    assert got[1]["cancels"] == ["j1"] and got[2]["run"] == ["preview", "B", False]


def test_back_to_a_lens_whose_stopped_preview_left_nothing_renders_it(page):
    got = page("startPreviewNow()", "selectLens('B'); tick(10)", "selectLens('A'); tick(10)", "stopped()")
    assert got[1]["run"] == ["preview", "A", True] and got[3]["run"] == ["preview", "A", False]


# ---- the size sentences belong to the full size of the lens and focus on screen

_SIZE_CASES = [("lens-limit", "false", "S-FS-LENSLIMIT"), ("guard", "true", "S-FS-MEMSMALL"),
               ("memory-cap", "false", "S-FS-CAPHINT"), ("guard", "false", "S-FS-TOOSMALL")]


def _reduced_full(reason, mem):
    px = 4096 if reason == "memory-cap" else 2048                          # the cap hint is for 4096 px and up
    small = {"reducedBy": reason, "scale": 0.5, "w": px, "h": px * 3 // 4}
    return (f"LIM.memoryReduced = (R) => !!R && {mem}; S.fmode = 'manual'; held('A'); held('B'); startFullNow('full'); "
            f"done(5, {{ engine: 'gpu' }}, {json.dumps(small)})")


@pytest.mark.parametrize("reason,mem,sentence", _SIZE_CASES)
def test_a_size_sentence_shows_for_its_own_lens_and_focus_only(page, reason, mem, sentence):
    got = page(_reduced_full(reason, mem), "selectLens('B')", "selectLens('A')", "S.focus = [0.7, 0.7]")
    assert [g["status"] for g in got] == [sentence, "", sentence, ""]


_REFUSE = "held('A'); held('B'); B.startFullSize = () => then({ jobId: null }); startFullNow('auto')"


def test_press_f_shows_only_where_the_full_size_was_refused(page):
    got = page(_REFUSE, "S.fmode = 'manual'; selectLens('B')", "selectLens('A')", "S.focus = [0.7, 0.7]",
               "S.focus = [0.4, 0.4]")
    assert [g["status"] for g in got] == ["S-FS-PRESSF", "", "S-FS-PRESSF", "", "S-FS-PRESSF"]


def test_press_f_is_not_hidden_by_another_lens_full_size(page):
    got = page("S.fmode = 'manual'; held('B'); startFullNow('full'); done(5)",
               "S.fmode = 'auto'; S.lensId = 'B'; B.startFullSize = () => then({ jobId: null }); startFullNow('auto')")
    assert got[1]["status"] == "S-FS-PRESSF"
