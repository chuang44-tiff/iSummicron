"""s36 Phase W adversarial tests: the subprocess pool, RealBridge races, error mapping, estimate and export.

Each test names the rule it attacks. Tests marked ``slow`` run the real renderer (kitchen, 1024-2048 px).
"""
from __future__ import annotations

import multiprocessing as mp
import os
import signal
import struct
import threading
import time
import zlib
from pathlib import Path

import numpy as np
import pytest
from _s36_adv import events, req, wait_for  # noqa: F401  (also puts tests/unit on sys.path)
from _s36_helpers import FakePool, make_real
from PIL import Image

from summicron.gui import _core, bridge, worker

REPO = Path(__file__).resolve().parents[2]
KITCHEN = REPO / "iphoneImage" / "Demo_input.HEIC"
needs_kitchen = pytest.mark.skipif(not KITCHEN.is_file(), reason="kitchen image absent")
FAKE = f"{worker.__name__}:fake_job_for_tests"


def _preq(tmp_path, name="o", **fake):
    return {"image_path": "x", "lens_id": "35", "focus_xy": [0.4, 0.39], "downres": 2048, "engine": "tiled",
            "out_png": str(tmp_path / f"{name}.png"), "fake": fake}


def _reaped(pid: int) -> bool:
    try:
        os.waitpid(pid, os.WNOHANG)
    except ChildProcessError:
        return True                       # not our child any more (reaped)
    return False


# =========================================================================== 1. pool races


def test_pool_grace_kill_fires_even_when_the_child_keeps_printing(tmp_path):
    """Section 2: 'on cancel: token first, then a kill after grace_s with no exit'. The grace check sits in the
    ``msg is None`` branch only, so a child that ignores the token but prints a line every < 50 ms is never killed."""
    pool = worker.RenderPool(grace_s=0.5, job_fn="_s36_w_jobs:chatty_stall")
    out: dict = {}
    t = threading.Thread(target=lambda: out.setdefault("r", pool.run(_preq(tmp_path), lambda s: None)), daemon=True)
    try:
        t.start()
        time.sleep(1.5)
        pool.cancel()
        t.join(0.5 + 4.0)
        stuck = t.is_alive()
    finally:
        pool.close()
        t.join(15)
    assert not stuck, "run() did not return 4 s after grace_s: the stalled, chatty child was never killed"
    assert out.get("r") == {"status": "cancelled"}


def test_pool_idle_child_death_does_not_fail_the_next_job(tmp_path):
    """A child that dies while IDLE (jetsam, crash between jobs) should be replaced before the next job is sent.
    Today the next job, which never started, comes back as WorkerDied."""
    with worker.RenderPool(job_fn=FAKE) as pool:
        assert pool.run(_preq(tmp_path, "a"), lambda s: None)["status"] == "done"
        pid = pool.pid
        os.kill(pid, signal.SIGKILL)
        wait_for(lambda: not pool._proc.is_alive(), 5)
        r = pool.run(_preq(tmp_path, "b"), lambda s: None)
        assert r["status"] == "done", f"a job sent to a dead idle child failed instead of running: {r}"


def test_pool_close_landing_during_respawn_leaves_no_live_child(tmp_path):
    """TOCTOU in ``_replace``: ``if not self._closed: self._spawn()``. A close() that lands between the check and the
    assignment in ``_spawn`` takes the OLD (dead) handle; the new child is started after close and never stopped.
    The interleaving is forced by running close() at the start of ``_spawn``."""
    pool = worker.RenderPool(job_fn=FAKE)
    orig_spawn = pool._spawn
    fired = {"n": 0}

    def spawn_after_close():
        if fired["n"] == 0:
            fired["n"] += 1
            th = threading.Thread(target=pool.close)
            th.start()
            th.join(10)
        orig_spawn()

    pool._spawn = spawn_after_close
    try:
        r = pool.run(_preq(tmp_path, mode="die"), lambda s: None)
        assert r["status"] in ("cancelled", "error")
        leaked = pool._proc is not None and pool._proc.is_alive()
    finally:
        if pool._proc is not None and pool._proc.is_alive():
            pool._proc.kill()
            pool._proc.join(5)
    assert not leaked, "a child spawned after close() is still alive (never closed, never reaped)"


def test_pool_recycles_leave_no_zombies_no_temp_and_no_fd_growth(tmp_path):
    """Section 2 (g): no zombies, no temp file; plus pipe/sentinel fds do not grow over many recycles."""
    pids = set()
    with worker.RenderPool(job_fn=FAKE, recycle_every=2) as pool:
        pool.run(_preq(tmp_path, "warm"), lambda s: None)
        fd0 = len(os.listdir("/dev/fd"))
        for i in range(16):
            r = pool.run(_preq(tmp_path, f"j{i}"), lambda s: None)
            assert r["status"] == "done"
            pids.add(r["pid"])
        mp.active_children()
        time.sleep(0.5)
        fd1 = len(os.listdir("/dev/fd"))
    assert len(pids) >= 8
    assert fd1 - fd0 <= 6, f"fds grew by {fd1 - fd0} over 8 recycles"
    wait_for(lambda: all(_reaped(p) for p in pids), 15)
    assert not list(tmp_path.glob("*.part"))


def test_pool_cancel_landing_on_the_result_keeps_the_next_job_clean(tmp_path):
    """A cancel that lands right after the child's result: the result is returned as is (the bridge drops it), and
    the next job is not born cancelled (the event is cleared)."""
    with worker.RenderPool(job_fn=FAKE) as pool:
        got = []

        def on_line(s):
            got.append(s)
            threading.Timer(0.0, pool.cancel).start()

        r = pool.run(_preq(tmp_path, "a", lines=["x"]), on_line)
        assert r["status"] in ("done", "cancelled")
        time.sleep(0.2)
        r2 = pool.run(_preq(tmp_path, "c"), lambda s: None)
        assert r2["status"] == "done"


# =========================================================================== 2. bridge races (fake pool)


def test_no_stopping_event_after_the_cancelled_terminal(tmp_path, monkeypatch):
    """Exactly one terminal event per job and nothing after it. ``startPreview`` decides ``hit`` under the lock but
    announces 'stopping' after releasing it (and after dropping the older queued tap, which emits through the slow
    sink). The scheduler meanwhile ends the running job as cancelled; the late 'stopping' progress follows it."""

    def sink(rec):
        if rec["type"] == "cancelled":
            time.sleep(0.3)               # evaluate_js is synchronous and can be slow

    hold = threading.Event()
    b, pool, o = make_real(tmp_path, monkeypatch, pool=FakePool(hold=hold, shape=(240, 320)), sink=sink)
    try:
        first = b.startPreview(req(o["imageId"]))["jobId"]
        wait_for(lambda: pool.active == 1)
        b.startPreview(req(o["imageId"], focusXY=[0.1, 0.1]))
        b.startPreview(req(o["imageId"], focusXY=[0.2, 0.2]))
        hold.set()
        wait_for(lambda: any(e["type"] == "done" for e in events(b)), 10)
        time.sleep(0.5)
        ev = [e for e in events(b) if e.get("jobId") == first]
        types = [(e["type"], e.get("stopping")) for e in ev]
        k = next(i for i, e in enumerate(ev) if e["type"] == "cancelled")
        assert ev[k + 1:] == [], f"events after the terminal 'cancelled' of {first}: {types[k:]}"
    finally:
        b._close()


def test_storm_of_ten_taps_never_touches_a_protected_export(tmp_path, monkeypatch):
    """Rule 1 + gate (a): an export plus 10 previews in 2 s: the export is never cancelled, one preview runs (the
    last), the other nine end as cancelled."""
    hold = threading.Event()
    b, pool, o = make_real(tmp_path, monkeypatch, pool=FakePool(hold=hold, shape=(240, 320)))
    try:
        ex = b.startFullSize(req(o["imageId"], size="full", exact=False, forExport=True))["jobId"]
        wait_for(lambda: pool.active == 1)
        ids = []
        for i in range(10):
            ids.append(b.startPreview(req(o["imageId"], focusXY=[0.05 + i * 0.09, 0.5]))["jobId"])
            time.sleep(0.2)
        assert pool.cancels == 0, "a preview tap reached the pool's cancel while a protected export ran"
        hold.set()
        wait_for(lambda: sum(e["type"] == "done" for e in events(b)) >= 2, 10)
        time.sleep(0.3)
        done = [e["jobId"] for e in events(b, "done")]
        assert done == [ex, ids[-1]]
        canc = {e["jobId"] for e in events(b, "cancelled")}
        assert canc == set(ids[:-1])
        assert len(pool.reqs) == 2
    finally:
        b._close()


# =========================================================================== 3. error mapping and odd paths


@pytest.fixture
def raw_real(tmp_path):
    """RealBridge over a fake pool with the REAL photo probe."""
    b = bridge.RealBridge(pool=FakePool(), tmp_root=tmp_path)
    yield b
    b._close()


def test_open_overlong_path_returns_an_error_instead_of_raising(raw_real):
    """'Nothing raises across the bridge'. ``Path.is_file()`` on Python 3.12 re-raises ENAMETOOLONG, so the
    OSError (whose text holds the path) crosses to JS."""
    p = "/tmp/" + "a" * 300 + ".heic"
    try:
        r = raw_real.openImage(p)
    except Exception as exc:  # noqa: BLE001
        pytest.fail(f"openImage raised {type(exc).__name__} across the bridge")
    assert r == {"error": "unreadable"}


def _bomb_png(path: Path, w=20000, h=20000):
    def chunk(t, d):
        return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xFFFFFFFF)

    ihdr = struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"\0")) +
                     chunk(b"IEND", b""))


def test_open_decompression_bomb_maps_to_unreadable(raw_real, tmp_path):
    """A file PIL refuses as a decompression bomb is an unreadable photo, not an internal error."""
    p = tmp_path / "bomb.png"
    _bomb_png(p)
    assert raw_real.openImage(str(p)) == {"error": "unreadable"}


def test_open_odd_inputs_map_to_kinds(raw_real, tmp_path):
    if not KITCHEN.exists():
        pytest.skip("iphoneImage sample not shipped in the public tree")
    txt = tmp_path / "notes.heic"
    txt.write_text("not a photo")
    assert raw_real.openImage(str(txt)) == {"error": "unreadable"}
    assert raw_real.openImage(str(tmp_path)) == {"error": "unreadable"}          # a dropped folder
    jpg = tmp_path / "plain.jpg"
    Image.new("RGB", (64, 48), (10, 20, 30)).save(jpg)
    assert raw_real.openImage(str(jpg)) == {"error": "no-depth"}
    trunc = tmp_path / "trunc.HEIC"
    trunc.write_bytes(KITCHEN.read_bytes()[:200_000])
    r = raw_real.openImage(str(trunc))
    assert r in ({"error": "unreadable"}, {"error": "no-depth"}), r


@pytest.mark.slow
@needs_kitchen
def test_open_unicode_space_and_symlink_names(raw_real, tmp_path):
    d = tmp_path / "Fotos mit Ümlaut ✓"
    d.mkdir()
    link = d / "küche photo 1.HEIC"
    link.symlink_to(KITCHEN)
    r = raw_real.openImage(str(link))
    assert r.get("hasDepth") is True and r["name"] == "küche photo 1.HEIC" and max(r["w"], r["h"]) == 5712


def test_drop_path_malformed_events():
    assert bridge.drop_path(None) is None
    assert bridge.drop_path({}) is None
    assert bridge.drop_path({"dataTransfer": {"files": "abc"}}) is None
    assert bridge.drop_path({"dataTransfer": {"files": [{"name": "a"}, {"pywebviewFullPath": "/b.heic"}]}}) == "/b.heic"
    # a non-dict entry before a real file aborts the whole scan
    assert bridge.drop_path({"dataTransfer": {"files": [None, {"pywebviewFullPath": "/b.heic"}]}}) == "/b.heic"


def test_clean_error_rejects_foreign_shapes():
    assert bridge._clean_error({"kind": "memory", "suggestionPx": True, "exc": "X"})["suggestionPx"] is None
    assert bridge._clean_error({"kind": "memory", "suggestionPx": 1536, "exc": "Mem/../x y"}) == {
        "kind": "memory", "suggestionPx": 1536, "exc": "Memxy"}
    assert bridge._clean_error("boom /Us" + "ers/me")["kind"] == "internal"
    assert bridge._clean_error({"kind": "no-depth", "suggestionPx": 9, "exc": "LeicaError"}) == {
        "kind": "no-depth", "suggestionPx": None, "exc": "Error"}


# =========================================================================== 4. memory estimate


@pytest.mark.slow
@needs_kitchen
def test_estimate_equals_the_renderer_second_guard(monkeypatch):
    """``_core.estimate_peak_bytes`` must be the renderer's own guard estimate for the same frame
    (s42: the edge layers' guard, which the kitchen's depth step selects)."""
    from summicron.render import convolve
    from summicron.render.api import RenderOptions, render_image

    calls = []
    orig = convolve._memory_guard

    def spy(h, w, d, **kw):
        calls.append((h, w, d, dict(kw)))
        return orig(h, w, d, **kw)

    monkeypatch.setattr(convolve, "_memory_guard", spy)
    render_image(RenderOptions(image_path=KITCHEN, tensor_path=_core.tensor_path("35"), focus_xy=(0.40, 0.39),
                               downres=1024, engine="tiled", save=False))
    layers = [c for c in calls if c[3].get("edge_layers")]
    assert layers, f"no edge-layer guard call: {calls}"
    h, w, d, kw = layers[0]
    kw.pop("on_progress", None)
    # the guard's own number, blend term included: replay the call under a budget it cannot fit
    monkeypatch.setattr(convolve, "_budget_bytes", lambda: 2**30)
    with pytest.raises(convolve.MemoryBudgetError) as refused:
        orig(h, w, d, **kw)
    want = refused.value.estimated_bytes
    assert _core.estimate_peak_bytes(h, w, "35") == want


@pytest.mark.parametrize("mem_gib, want", [(16, (True, 4096)), (128, (True, None)), (8, (False, None))])
def test_auto_long_edge_on_faked_memory(monkeypatch, mem_gib, want):
    monkeypatch.setattr(_core, "physical_memory_bytes", lambda: mem_gib * 2**30)
    assert _core.auto_long_edge(5712, 4284, "35") == want


def test_auto_long_edge_jobid_null_on_a_small_mac(tmp_path, monkeypatch):
    monkeypatch.setattr(_core, "physical_memory_bytes", lambda: 8 * 2**30)
    b, pool, o = make_real(tmp_path, monkeypatch, size=(4284, 5712))
    try:
        assert b.startFullSize(req(o["imageId"], size="auto", exact=False, forExport=False)) == {"jobId": None}
        # an export never gets a null id (it uses the renderer guard)
        assert b.startFullSize(req(o["imageId"], size="full", exact=False, forExport=True))["jobId"]
    finally:
        b._close()


# =========================================================================== 5. export


def test_write_jpeg_is_the_convolve_call_and_atomic(tmp_path):
    rng = np.random.default_rng(3)
    arr = rng.integers(0, 256, (97, 131, 3), dtype=np.uint8)
    a = tmp_path / "a.jpg"
    bridge.write_jpeg(arr, str(a))
    ref = tmp_path / "ref.jpg"
    Image.fromarray(arr, mode="RGB").save(str(ref), "JPEG", quality=95)
    assert a.read_bytes() == ref.read_bytes()
    with Image.open(a) as im:
        assert "exif" not in im.info and "icc_profile" not in im.info
    assert not list(tmp_path.glob("*.part"))
    # a failing write leaves neither the target nor the temp
    bad = tmp_path / "nodir" / "x.jpg"
    with pytest.raises(OSError):
        bridge.write_jpeg(arr, str(bad))
    assert not (tmp_path / "nodir").exists()


# =========================================================================== 6. real pool, real renderer


@pytest.mark.slow
@needs_kitchen
def test_real_pool_memory_error_carries_suggestion_across_the_process(tmp_path, monkeypatch):
    """W-7 via the pool: the memory guard raises in the child; the mapped record keeps suggestionPx."""
    # 3.5 GiB is this scenario's input, not a product limit: the edge layers' estimate plus its blend term
    # has a floor of about 3 GiB, and the budget must leave room for some smaller size to be suggested
    monkeypatch.setenv("ISUMMICRON_MAX_BYTES", str(int(3.5 * 2**30)))   # read by the spawned child
    with worker.RenderPool() as pool:
        r = pool.run({"image_path": str(KITCHEN), "lens_id": "35", "focus_xy": [0.40, 0.39], "downres": 2048,
                      "engine": "tiled", "out_png": str(tmp_path / "m.png")}, lambda s: None)
    assert r["status"] == "error", r
    err = bridge._clean_error(r["error"])
    assert err["kind"] == "memory" and isinstance(err["suggestionPx"], int) and 0 < err["suggestionPx"] < 2048, r
    assert not list(tmp_path.iterdir())


@pytest.mark.slow
@needs_kitchen
def test_real_bridge_preview_stages_and_sharpness_note(tmp_path):
    """One real preview through RealBridge + RenderPool: the stage never goes back after blur, the front-pass
    window stays at blur. s42: the edge layers have no pre-snap output, so no 'Center SSIM' warning
    (page note ``sharpness``) comes from this photo. A warning crossing the pool into a page note is
    pinned by test_real_pool_warning_reaches_the_page_as_a_note."""
    b = bridge.RealBridge(tmp_root=tmp_path)
    try:
        o = b.openImage(str(KITCHEN))
        jid = b.startPreview({"imageId": o["imageId"], "lensId": "35", "focusXY": [0.40, 0.39]})["jobId"]
        wait_for(lambda: any(e["type"] in ("done", "error") and e.get("jobId") == jid for e in events(b)), 180)
        ev = [e for e in events(b) if e.get("jobId") == jid]
        assert ev[-1]["type"] == "done", ev[-1]
        stages = [e["stage"] for e in ev if e["type"] == "progress"]
        order = ["read-photo", "load-lens", "read-depth", "prepare", "blur", "finish"]   # the renderer's own order
        ranks = [order.index(s) for s in stages if s in order]
        back = [(stages[i], stages[i + 1]) for i in range(len(ranks) - 1) if ranks[i + 1] < ranks[i]
]
        assert not back, f"stage went backwards: {back}  full: {stages}"
        notes = [e["code"] for e in ev if e["type"] == "note"]
        assert "sharpness" not in notes, f"a Center SSIM warning from a layered render: {notes}"
    finally:
        b._close()
    assert not mp.active_children()


# =========================================================================== 7. RealBridge over the real pool (fake jobs)


@pytest.fixture
def pooled(tmp_path, monkeypatch):
    def make(job_fn="_s36_w_jobs:slow_coop", **kw):
        pool = worker.RenderPool(job_fn=job_fn, **kw)
        b, _, o = make_real(tmp_path, monkeypatch, pool=pool)
        made.append(b)
        return b, pool, o

    made: list = []
    yield make
    for b in made:
        b._close()


def test_real_pool_storm_of_ten_taps_shows_only_the_last(pooled):
    b, pool, o = pooled()
    ids = []
    for i in range(10):
        ids.append(b.startPreview(req(o["imageId"], focusXY=[0.05 + i * 0.09, 0.5]))["jobId"])
        time.sleep(0.2)
    wait_for(lambda: any(e["type"] == "done" for e in events(b)), 15)
    time.sleep(0.5)
    assert [e["jobId"] for e in events(b, "done")] == [ids[-1]]
    assert {e["jobId"] for e in events(b, "cancelled")} == set(ids[:-1])
    assert not events(b, "error")
    pngs = sorted(p.name for p in b._tmp.glob("*.png") if "original" not in p.name)
    assert pngs == [f"{ids[-1]}.png"], pngs
    assert not list(b._tmp.glob("*.part"))


def test_real_pool_warning_reaches_the_page_as_a_note(pooled):
    b, pool, o = pooled(job_fn="_s36_w_jobs:ssim_warning")
    jid = b.startPreview(req(o["imageId"]))["jobId"]
    wait_for(lambda: any(e["type"] == "done" and e["jobId"] == jid for e in events(b)), 15)
    assert "sharpness" in [e["code"] for e in events(b, "note")]


def test_real_pool_cancel_of_an_export_leaves_no_file(pooled):
    b, pool, o = pooled()
    ex = b.startFullSize(req(o["imageId"], size="full", exact=False, forExport=True))["jobId"]
    time.sleep(0.4)
    b.cancel(ex)
    wait_for(lambda: any(e["type"] == "cancelled" and e["jobId"] == ex for e in events(b)), 10)
    assert not list(b._tmp.glob(f"{ex}*"))
    assert b.saveFullSize(ex) == {"error": "internal"}
    nxt = b.startPreview(req(o["imageId"]))["jobId"]
    wait_for(lambda: any(e["type"] == "done" and e["jobId"] == nxt for e in events(b)), 15)


def test_real_pool_cancel_during_respawn(pooled):
    """recycle_every=1: every job is followed by an eager respawn; a tap that lands while the new child boots is
    cancelled without a kill, and the next job runs."""
    b, pool, o = pooled(recycle_every=1)
    a = b.startPreview(req(o["imageId"]))["jobId"]
    wait_for(lambda: any(e["type"] == "done" and e["jobId"] == a for e in events(b)), 15)
    c = b.startPreview(req(o["imageId"], focusXY=[0.1, 0.1]))["jobId"]
    b.cancel(c)
    wait_for(lambda: any(e["type"] == "cancelled" and e["jobId"] == c for e in events(b)), 10)
    d = b.startPreview(req(o["imageId"], focusXY=[0.2, 0.2]))["jobId"]
    wait_for(lambda: any(e["type"] in ("done", "error") and e["jobId"] == d for e in events(b)), 15)
    assert events(b, "done")[-1]["jobId"] == d


def test_real_pool_close_mid_run_leaves_no_child_and_no_temp(pooled):
    b, pool, o = pooled()
    b.startPreview(req(o["imageId"]))
    time.sleep(0.4)
    pid = pool.pid
    t0 = time.monotonic()
    b._close()
    took = time.monotonic() - t0
    assert took < 5, took
    assert not pool._proc.is_alive()
    wait_for(lambda: _reaped(pid), 5)
    assert not b._tmp.exists()


def test_write_jpeg_two_concurrent_saves_to_one_target(tmp_path):
    """Both saves share the temp name ``<target>.part``: the loser's ``os.replace`` finds no temp and the call
    reports an error (saveFullSize -> internal) although the file was written."""
    arr = np.random.default_rng(0).integers(0, 256, (1500, 2000, 3), dtype=np.uint8)
    errs = []
    for i in range(5):
        t = str(tmp_path / f"dup{i}.jpg")

        def go(t=t):
            try:
                bridge.write_jpeg(arr, t)
            except OSError as exc:
                errs.append(type(exc).__name__)

        th = [threading.Thread(target=go) for _ in range(2)]
        for x in th:
            x.start()
        for x in th:
            x.join()
    assert not errs, f"concurrent saves to one target failed: {errs}"


def test_concurrent_opens_get_distinct_image_ids(tmp_path, monkeypatch):
    """pywebview runs each API call on its own thread; ``self._counter += 1`` then reading it is not atomic."""
    import sys

    b, _, _ = make_real(tmp_path, monkeypatch)
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    ids, photo = [], tmp_path / "photo.heic"
    try:
        th = [threading.Thread(target=lambda: ids.append(b.openImage(str(photo))["imageId"])) for _ in range(64)]
        for x in th:
            x.start()
        for x in th:
            x.join()
    finally:
        sys.setswitchinterval(old)
        b._close()
    assert len(set(ids)) == len(ids), f"{len(ids) - len(set(ids))} duplicate image ids"
