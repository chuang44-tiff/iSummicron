"""RealBridge headless: a fake pool (the frozen worker interface) and a fake photo probe. No renderer, no HEIC."""
import io
import re
import threading

import numpy as np
import pytest
from _s36_helpers import LINES, FakePool, events, make_real, wait_for
from PIL import Image

from summicron.gui import _core, bridge, lenses, messages


def _req(iid, **kw):
    return {"imageId": iid, "lensId": "35", "focusXY": [0.4, 0.39], **kw}


def _png_bytes(b, url):
    return b._images.get(url[5:-4])


def _done(b, jid):
    return next(e for e in events(b, "done") if e["jobId"] == jid)


@pytest.fixture
def real(tmp_path, monkeypatch):
    b, pool, opened = make_real(tmp_path, monkeypatch)
    yield b, pool, opened
    b._close()


# ---- open / focus / lenses

def test_open_returns_contract_keys_and_the_original_url(real):
    b, _, o = real
    assert set(o) == {"imageId", "name", "w", "h", "hasDepth", "originalUrl"}
    assert (o["name"], o["w"], o["h"], o["hasDepth"]) == ("photo.heic", 320, 240, True)
    assert _png_bytes(b, o["originalUrl"])[:8] == b"\x89PNG\r\n\x1a\n"


def test_open_refuses_a_photo_without_lidar(tmp_path, monkeypatch):
    b, _, o = make_real(tmp_path, monkeypatch, depth=None)
    assert o == {"error": "no-depth"}
    b._close()


def test_open_errors(real, tmp_path, monkeypatch):
    b, _, _ = real
    assert b.openImage(str(tmp_path / "nope.heic")) == {"error": "unreadable"}
    assert b.openImage(None) == {"error": "bad-input"}
    assert b.openImage(12) == {"error": "bad-input"}

    def boom(path, display_px=2048):
        raise _core.UnreadableError("ValueError")

    monkeypatch.setattr(_core, "probe_photo", boom)
    f = tmp_path / "x.heic"
    f.write_bytes(b"1")
    assert b.openImage(str(f)) == {"error": "unreadable"}

    def boom2(path, display_px=2048):
        raise RuntimeError("secret /Us" + "ers/someone/path")

    monkeypatch.setattr(_core, "probe_photo", boom2)
    assert b.openImage(str(f)) == {"error": "internal"}


def test_focus_info_reads_the_depth_grid(real):
    b, _, o = real
    assert b.focusInfo(o["imageId"], 0.4, 0.4) == {"depthM": 2.5, "snapXY": None}
    assert b.focusInfo("nope", 0.4, 0.4) == {"depthM": None, "snapXY": None}
    assert b.focusInfo(o["imageId"], float("nan"), 0.4) == {"depthM": None, "snapXY": None}


def test_list_lenses_uses_lenses_module(real):
    b, _, _ = real
    assert b.listLenses() == [e.as_json() for e in lenses.list_lenses()]


def test_public_surface_is_the_contract_only(real):
    b, _, _ = real
    pub = {n for n in dir(b) if not n.startswith("_")}
    assert pub == {"chooseImage", "openImage", "focusInfo", "listLenses", "startPreview", "startFullSize", "protect",
                   "fullSizeRegion", "saveFullSize", "cancel", "revealInFinder", "attach_window"}


# ---- preview

def test_preview_request_and_events(real):
    b, pool, o = real
    jid = b.startPreview(_req(o["imageId"]))["jobId"]
    assert wait_for(lambda: any(e["type"] == "done" for e in events(b)))
    (req,) = pool.reqs
    assert set(req) == {"image_path", "lens_id", "focus_xy", "downres", "engine", "out_png"}
    assert (req["lens_id"], req["focus_xy"], req["downres"], req["engine"]) == ("35", [0.4, 0.39], 2048, "gpu")
    assert "bright_stamp" not in req and "lens" not in req
    d = _done(b, jid)
    assert set(d) == {"type", "jobId", "kind", "imageUrl", "w", "h", "scale", "anchorM", "settings", "reducedBy",
                      "unmapped", "elapsedS", "imageId", "lensId", "focusXY"}
    assert d["kind"] == "preview" and d["anchorM"] == 0.618 and d["settings"]["engine"] == "gpu"
    assert d["focusXY"] == [0.4, 0.39] and d["unmapped"] == 0 and d["reducedBy"] is None
    got = np.asarray(Image.open(io.BytesIO(_png_bytes(b, d["imageUrl"]))).convert("RGB"))
    assert got.shape == (d["h"], d["w"], 3)
    codes = [(e["type"], e.get("code") or e.get("stage")) for e in events(b)]
    assert ("note", "depth-lidar") in codes and ("note", "hdr-tone") in codes and ("note", "engine-fast") in codes
    assert not [e for e in events(b, "note") if e["code"] == "other"]


def test_events_carry_no_renderer_text(real):
    b, _, o = real
    b.startPreview(_req(o["imageId"]))
    assert wait_for(lambda: any(e["type"] == "done" for e in events(b)))
    blob = repr(events(b))
    assert not messages.BAN.search(blob) and "/Users" not in blob and "--" not in blob and "npz" not in blob


def _mark_front_pass(b):
    """Wrap the bridge's line handler: remember how many events existed when each marker line was delivered."""
    seen = {}
    orig = b._on_line

    def on_line(job, line):
        s_ = str(line).strip()
        for key in ("front-pass:", "front-focus:", "layered_gather:"):
            if s_.startswith(key):
                seen[key] = len(b._sent)
        orig(job, line)

    b._on_line = on_line
    return seen


def _first_finish(b):
    return next(i for i, e in enumerate(b._sent) if e["type"] == "progress" and e["stage"] == "finish")


def test_front_pass_holds_the_stage_at_blur_until_it_ends(real):
    b, _, o = real
    seen = _mark_front_pass(b)
    b.startPreview(_req(o["imageId"]))
    assert wait_for(lambda: any(e["type"] == "done" for e in events(b)))
    # layered_gather (a "finish" line) arrives before front-pass and must not move the stage off blur:
    # no finish event exists until the front-pass line has been delivered
    assert seen["layered_gather:"] <= seen["front-pass:"]
    assert _first_finish(b) >= seen["front-pass:"]
    stages = [e["stage"] for e in events(b, "progress")]
    assert "finish" in stages and "other" not in stages


def test_the_front_pass_test_fails_without_hold_blur(tmp_path, monkeypatch):
    """Mutation check of the test above: with the hold disabled, finish shows up before front-pass is delivered."""
    monkeypatch.setattr(bridge.RealBridge, "_feed_records", bridge._SchedulerBase._feed_records)
    b, _, o = make_real(tmp_path, monkeypatch)
    seen = _mark_front_pass(b)
    b.startPreview(_req(o["imageId"]))
    assert wait_for(lambda: any(e["type"] == "done" for e in events(b)))
    assert _first_finish(b) < seen["front-pass:"]
    b._close()


def test_front_lines_map_to_existing_codes_and_never_a_new_stage():
    m = messages.map_line
    assert m("  front-focus: signed (schema 2.0), front_px=85628 (2.722%), max_dp=0.055 D")[0]["code"] == "prepare"
    assert m("  front-pass: active_front_slabs=1/12, K=91")[0]["code"] == "finish"
    assert m("  front-composite: front_px=2.722%, front_slabs=1/12")[0]["code"] == "finish"
    for ln in LINES:
        for r in m(ln):
            assert r["code"] in messages.STAGE_CODES + messages.NOTE_CODES


def test_no_front_pixels_means_no_hold(tmp_path, monkeypatch):
    lines = [ln.replace("front_px=85628", "front_px=0") for ln in LINES]
    b, _, o = make_real(tmp_path, monkeypatch, pool=FakePool(lines=lines, shape=(240, 320)))
    seen = _mark_front_pass(b)
    b.startPreview(_req(o["imageId"]))
    assert wait_for(lambda: any(e["type"] == "done" for e in events(b)))
    # the layered_gather line moves the stage to finish at once, well before the front-pass line arrives
    assert _first_finish(b) < seen["front-pass:"]
    b._close()


# ---- a lens added to the registry flows through the rack and the worker

def _register_third_lens(monkeypatch):
    from summicron.render import _artifacts

    monkeypatch.setitem(_artifacts.LENS_ARTIFACTS, "60", _artifacts.LENS_ARTIFACTS["35"])   # a third registry key


def test_a_third_lens_flows_through_list_lenses_and_the_request(tmp_path, monkeypatch):
    """Parent side, FakePool: the registry key shows up in listLenses and is accepted and forwarded as lens_id.
    (A spawned child does not inherit this monkeypatch; the child-side half is the next test.)"""
    _register_third_lens(monkeypatch)
    b, pool, o = make_real(tmp_path, monkeypatch)
    ids = [e["id"] for e in b.listLenses()]
    assert ids[:2] == ["35", "50"] and "60" in ids  # the shipped pair is the required subset
    from summicron.render import _artifacts as _art
    assert ids == list(_art.LENS_ARTIFACTS)  # the registry (which includes the injected 60), in order
    r = b.startPreview({**_req(o["imageId"]), "lensId": "60"})
    assert "jobId" in r and wait_for(lambda: events(b, "done"))
    assert pool.reqs[0]["lens_id"] == "60"
    assert b.startPreview({**_req(o["imageId"]), "lensId": "61"}) == {"error": "bad-input"}
    b._close()


def test_a_third_lens_reaches_render_options_in_the_worker_function(tmp_path, monkeypatch):
    """Child-side logic run in-process (so the registry patch applies): render_job resolves the new key through
    the registry to the RenderOptions tensor_path, with no per-lens table in the worker."""
    import types

    from summicron.gui import worker
    from summicron.render import _artifacts, api

    _register_third_lens(monkeypatch)
    got = {}

    def fake_render_image(opts, on_progress=None, cancel=None):
        got["opts"] = opts
        return types.SimpleNamespace(output_u8=np.zeros((8, 6, 3), np.uint8),
                                     diagnostics=types.SimpleNamespace(resolved={"depth_source": "lidar"}, warnings=()))

    monkeypatch.setattr(api, "render_image", fake_render_image)
    out = tmp_path / "o.png"
    res = worker.render_job({"image_path": str(tmp_path / "x.heic"), "lens_id": "60", "focus_xy": [0.4, 0.4],
                             "downres": 2048, "engine": "tiled", "out_png": str(out)}, lambda s: None, threading.Event())
    assert res["status"] == "done" and out.is_file()
    assert got["opts"].tensor_path == _artifacts.default_tensor_path("60")


# ---- the memory retry at the renderer's own suggestion

def _memory_then_ok(sug=3584):
    calls = []

    def result(req):
        calls.append(req["downres"])
        if len(calls) <= 2:        # the gpu try and its CPU retry at full size are both refused
            return {"status": "error", "error": {"kind": "memory", "suggestionPx": sug, "exc": "MemoryBudgetError"}}
        return FakePool(shape=(3000, 4000)).run(req, lambda s: None)

    return FakePool(result=result, shape=(3000, 4000)), calls


@pytest.mark.parametrize("export", [False, True])
def test_memory_retry_at_a_suggested_multiple_of_64_is_accepted_and_ends_in_done(tmp_path, monkeypatch, export):
    pool, calls = _memory_then_ok(3584)
    b, pool, o = make_real(tmp_path, monkeypatch, size=(3000, 4000), pool=pool)
    r = b.startFullSize(_req(o["imageId"], size="full", exact=False, forExport=export))
    assert wait_for(lambda: events(b, "error"))
    (e,) = events(b, "error")
    assert (e["kind"], e["suggestionPx"]) == ("memory", 3584) and e["jobId"] == r["jobId"]
    r2 = b.startFullSize(_req(o["imageId"], size=e["suggestionPx"], exact=False, forExport=export))
    assert "error" not in r2 and r2["jobId"] != r["jobId"]
    assert wait_for(lambda: events(b, "done"))
    assert calls == [None, None, 3584]
    assert [d["jobId"] for d in events(b, "done")] == [r2["jobId"]]
    b._close()


@pytest.mark.parametrize("bad", [3583, 128, 192, 0, -64, True, False, 4160, 3584.0, "3584", None, [3584]])
@pytest.mark.parametrize("export", [False, True])
def test_a_bad_full_size_is_rejected_without_starting_anything(tmp_path, monkeypatch, bad, export):
    b, pool, o = make_real(tmp_path, monkeypatch, size=(3000, 4000), pool=FakePool(shape=(3000, 4000)))
    # 4160 is a multiple of 64 but beyond the 4000 px long edge; 4096 and 2048 stay accepted (fixed steps)
    assert b.startFullSize(_req(o["imageId"], size=bad, exact=False, forExport=export)) == {"error": "bad-input"}
    assert not pool.reqs and not events(b)
    b._close()


def test_size_validator_is_strict_without_a_long_edge():
    assert bridge._valid_size(4096) and bridge._valid_size(2048) and bridge._valid_size("auto")
    assert not bridge._valid_size(3584) and not bridge._valid_size(True)
    assert bridge._valid_size(3584, 4000) and bridge._valid_size(256, 4000) and bridge._valid_size(4000 // 64 * 64, 4000)
    assert not bridge._valid_size(4160, 4000) and not bridge._valid_size(255, 4000) and not bridge._valid_size(True, 4000)


def test_stub_keeps_the_contract_v1_size_set(tmp_path):
    from _s36_helpers import make_bridge

    b, iid = make_bridge(tmp_path)
    assert b.startFullSize({"imageId": iid, "lensId": b.listLenses()[0]["id"],
                            "focusXY": [0.4, 0.4], "size": 3584, "exact": False, "forExport": False}) == {"error": "bad-input"}
    b._close()


def test_newest_preview_wins_and_one_terminal_event_each(tmp_path, monkeypatch):
    hold = threading.Event()
    b, pool, o = make_real(tmp_path, monkeypatch, pool=FakePool(hold=hold, shape=(240, 320)))
    ids = [b.startPreview(_req(o["imageId"]))["jobId"] for _ in range(6)]
    assert wait_for(lambda: pool.reqs)
    hold.set()
    assert wait_for(lambda: len([e for e in events(b) if e["type"] in ("done", "cancelled")]) == 6)
    end = [(e["type"], e["jobId"]) for e in events(b) if e["type"] in ("done", "cancelled", "error")]
    assert sorted(j for _, j in end) == sorted(ids)             # exactly one terminal event per job
    assert [j for t, j in end if t == "done"] == [ids[-1]]
    assert pool.max_active == 1
    b._close()


# ---- cancel and errors

def test_cancel_reaches_the_pool_and_gives_one_cancelled_event(tmp_path, monkeypatch):
    hold = threading.Event()
    b, pool, o = make_real(tmp_path, monkeypatch, pool=FakePool(hold=hold, shape=(240, 320)))
    jid = b.startFullSize(_req(o["imageId"], size="full", exact=False, forExport=True))["jobId"]
    assert wait_for(lambda: pool.reqs)
    b.cancel(jid)
    assert wait_for(lambda: any(e["type"] == "cancelled" for e in events(b)))
    assert pool.cancels >= 1
    assert [e["type"] for e in events(b) if e["type"] in ("done", "cancelled", "error")] == ["cancelled"]
    assert any(e["type"] == "progress" and e["stopping"] for e in events(b))
    b._close()


def test_a_result_arriving_after_cancel_is_dropped_and_leaves_no_file(tmp_path, monkeypatch):
    hold = threading.Event()
    b, pool, o = make_real(tmp_path, monkeypatch, pool=FakePool(hold=hold, shape=(240, 320)))
    jid = b.startFullSize(_req(o["imageId"], size="full", exact=False, forExport=True))["jobId"]
    assert wait_for(lambda: pool.reqs)
    b._jobs[jid].token.set()          # cancel requested, but the pool still finishes the render
    hold.set()
    assert wait_for(lambda: any(e["type"] == "cancelled" for e in events(b)))
    assert not events(b, "done")
    assert not (b._tmp / f"{jid}.png").exists()
    b._close()


@pytest.mark.parametrize("err,kind,sug", [
    ({"kind": "memory", "suggestionPx": 4096, "exc": "MemoryBudgetError"}, "memory", 4096),
    ({"kind": "internal", "suggestionPx": None, "exc": "WorkerDied"}, "internal", None),
    ({"kind": "no-depth", "suggestionPx": 5, "exc": "NoDepthError"}, "no-depth", None),
    ({"kind": "weird", "suggestionPx": "x", "exc": "A b/c --x"}, "internal", None),
    ("not a dict", "internal", None),
])
def test_pool_errors_become_one_clean_error_event(tmp_path, monkeypatch, err, kind, sug):
    b, _, o = make_real(tmp_path, monkeypatch, pool=FakePool(result={"status": "error", "error": err}, shape=(240, 320)))
    jid = b.startPreview(_req(o["imageId"]))["jobId"]
    assert wait_for(lambda: any(e["type"] == "error" for e in events(b)))
    (e,) = events(b, "error")
    assert (e["jobId"], e["kind"], e["suggestionPx"]) == (jid, kind, sug)
    assert set(e) == {"type", "jobId", "kind", "suggestionPx", "exc"} and re.fullmatch(r"\w+", e["exc"])
    assert not events(b, "done")
    b._close()


def test_a_pool_that_raises_gives_one_internal_error_and_the_worker_survives(tmp_path, monkeypatch):
    calls = []

    def result(req):
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("secret /Us" + "ers/x")
        return FakePool(shape=(240, 320)).run(req, lambda s: None)

    b, _, o = make_real(tmp_path, monkeypatch, pool=FakePool(result=result, shape=(240, 320)))
    b.startPreview(_req(o["imageId"]))
    assert wait_for(lambda: events(b, "error"))
    assert events(b, "error")[0]["kind"] == "internal" and "secret" not in repr(events(b))
    b.startPreview(_req(o["imageId"]))
    assert wait_for(lambda: events(b, "done"))
    b._close()


def test_tiled_refusal_is_answered_before_the_pool_and_exact_retry_runs_reference(tmp_path, monkeypatch):
    monkeypatch.setattr(_core, "tiled_refused", lambda lens: True)
    b, pool, o = make_real(tmp_path, monkeypatch)
    b.startPreview(_req(o["imageId"]))
    assert wait_for(lambda: events(b, "error"))
    e = events(b, "error")[0]
    assert (e["kind"], e["exc"]) == ("tiled-refused", "ValueError") and not pool.reqs
    jid = b.startPreview(_req(o["imageId"], exact=True))["jobId"]
    assert wait_for(lambda: events(b, "done"))
    assert pool.reqs[0]["engine"] == "reference" and _done(b, jid)["settings"]["engine"] == "reference"
    b._close()


def test_shipped_lenses_never_refuse_tiled():
    for lid in _core.lens_ids():
        assert _core.tiled_refused(lid) is False


# ---- full size, export, regions

def test_full_size_sizes_map_to_downres(tmp_path, monkeypatch):
    b, pool, o = make_real(tmp_path, monkeypatch, size=(3000, 4000), pool=FakePool())
    for n, size in enumerate(("full", 4096, 2048), 1):       # 4096 >= the 4000 px long edge: full size
        b.startFullSize(_req(o["imageId"], size=size, exact=False, forExport=False))
        assert wait_for(lambda: len(events(b, "done")) == n)
    assert [r["downres"] for r in pool.reqs] == [None, None, 2048]
    b._close()


def test_auto_size_follows_the_memory_rule(tmp_path, monkeypatch):
    b, pool, o = make_real(tmp_path, monkeypatch, size=(3000, 4000), pool=FakePool())
    monkeypatch.setattr(_core, "physical_memory_bytes", lambda: 1 << 20)       # nothing fits
    assert b.startFullSize(_req(o["imageId"], size="auto", exact=False, forExport=False)) == {"jobId": None}
    assert not pool.reqs
    monkeypatch.setattr(_core, "physical_memory_bytes", lambda: 1 << 50)       # everything fits: full size
    jid = b.startFullSize(_req(o["imageId"], size="auto", exact=False, forExport=False))["jobId"]
    assert wait_for(lambda: events(b, "done"))
    assert pool.reqs[0]["downres"] is None and _done(b, jid)["reducedBy"] is None
    # only 3072 fits
    one = _core.estimate_peak_bytes(2304, 3072, "35")
    monkeypatch.setattr(_core, "physical_memory_bytes", lambda: int(one / _core.MEM_FRACTION) + 1)
    jid = b.startFullSize(_req(o["imageId"], size="auto", exact=False, forExport=False))["jobId"]
    assert wait_for(lambda: len(events(b, "done")) == 2)
    assert pool.reqs[1]["downres"] == 3072 and _done(b, jid)["reducedBy"] == "memory-cap"
    assert any(e["code"] == "reduced" and e["params"] == {"px": 3072} for e in events(b, "note"))
    b._close()


def test_guard_reduction_after_a_memory_error_is_labelled_guard(tmp_path, monkeypatch):
    # refused twice: the gpu try and its CPU retry
    seq = [{"status": "error", "error": {"kind": "memory", "suggestionPx": 2048, "exc": "MemoryBudgetError"}}] * 2

    def result(req):
        return seq.pop(0) if seq else FakePool(shape=(120, 160)).run(req, lambda s: None)

    b, _, o = make_real(tmp_path, monkeypatch, size=(3000, 4000), pool=FakePool(result=result, shape=(120, 160)))
    b.startFullSize(_req(o["imageId"], size="full", exact=False, forExport=False))
    assert wait_for(lambda: events(b, "error"))
    jid = b.startFullSize(_req(o["imageId"], size=2048, exact=False, forExport=False))["jobId"]
    assert wait_for(lambda: events(b, "done"))
    assert _done(b, jid)["reducedBy"] == "guard"
    b._close()


def test_export_saves_the_exact_pil_jpeg_without_metadata(tmp_path, monkeypatch):
    out = tmp_path / "x" / "photo-35mm-f2.jpg"
    out.parent.mkdir()
    b, pool, o = make_real(tmp_path, monkeypatch, dialogs={"save": lambda name: str(out)})
    jid = b.startFullSize(_req(o["imageId"], size="full", exact=False, forExport=True))["jobId"]
    assert wait_for(lambda: events(b, "done"))
    r = b.saveFullSize(jid)
    assert r == {"path": str(out)}
    rendered = np.asarray(Image.open(b._held[jid]["path"]).convert("RGB"))
    buf = io.BytesIO()
    Image.fromarray(rendered, mode="RGB").save(buf, "JPEG", quality=95)
    assert out.read_bytes() == buf.getvalue()
    assert "exif" not in Image.open(out).info and not list(out.parent.glob("*.part"))
    b._close()


def test_export_save_cancel_and_failure_leave_nothing(tmp_path, monkeypatch):
    b, _, o = make_real(tmp_path, monkeypatch, dialogs={"save": lambda name: None})
    jid = b.startFullSize(_req(o["imageId"], size="full", exact=False, forExport=True))["jobId"]
    assert wait_for(lambda: events(b, "done"))
    assert b.saveFullSize(jid) == {"cancelled": True}
    b._dialogs["save"] = lambda name: str(tmp_path / "missing_dir" / "a.jpg")
    assert b.saveFullSize(jid) == {"error": "internal"}
    assert b.saveFullSize("nope") == {"error": "bad-input"}
    b._close()


def test_held_export_is_instant_and_makes_no_second_render(real):
    b, pool, o = real
    v = b.startFullSize(_req(o["imageId"], size="full", exact=False, forExport=False))["jobId"]
    assert wait_for(lambda: events(b, "done"))
    x = b.startFullSize(_req(o["imageId"], size="full", exact=False, forExport=True))["jobId"]
    assert wait_for(lambda: len(events(b, "done")) == 2)
    assert len(pool.reqs) == 1 and x != v
    d = _done(b, x)
    assert d["imageUrl"] == _done(b, v)["imageUrl"] and d["kind"] == "fullsize"
    assert b.fullSizeRegion(x, 0, 0, 64, 64)["url"].startswith("/img/")


def test_export_adopts_a_running_view(tmp_path, monkeypatch):
    hold = threading.Event()
    b, pool, o = make_real(tmp_path, monkeypatch, pool=FakePool(hold=hold, shape=(240, 320)))
    v = b.startFullSize(_req(o["imageId"], size="full", exact=False, forExport=False))["jobId"]
    assert wait_for(lambda: pool.reqs)
    assert b.startFullSize(_req(o["imageId"], size="full", exact=False, forExport=True))["jobId"] == v
    b.startPreview(_req(o["imageId"]))          # a later tap must not stop the protected job
    hold.set()
    assert wait_for(lambda: any(e["type"] == "done" and e["jobId"] == v for e in events(b)))
    assert b.protect(v) == {"ok": False}
    b._close()


def test_region_crops_the_finished_png_and_validates(real):
    b, _, o = real
    jid = b.startFullSize(_req(o["imageId"], size="full", exact=False, forExport=False))["jobId"]
    assert wait_for(lambda: events(b, "done"))
    full = np.asarray(Image.open(b._held[jid]["path"]).convert("RGB"))
    r = b.fullSizeRegion(jid, 10, 20, 50, 40)
    crop = np.asarray(Image.open(io.BytesIO(_png_bytes(b, r["url"]))).convert("RGB"))
    assert np.array_equal(crop, full[20:60, 10:60])
    assert b.fullSizeRegion(jid, float("nan"), 0, 5, 5) == {"error": "bad-input"}
    assert b.fullSizeRegion("nope", 0, 0, 5, 5) == {"error": "bad-input"}


def test_close_closes_the_pool_and_removes_the_temp_dir(tmp_path, monkeypatch):
    b, pool, _ = make_real(tmp_path, monkeypatch)
    tmp = b._tmp
    b._close()
    assert pool.closed and not tmp.exists()


def test_old_previews_are_pruned(tmp_path, monkeypatch):
    monkeypatch.setattr(bridge, "KEEP_PREVIEWS", 3)
    b, _, o = make_real(tmp_path, monkeypatch)
    for _ in range(6):
        b.startPreview(_req(o["imageId"]))
        assert wait_for(lambda: b._running is None and b._pending_preview is None)
    assert wait_for(lambda: len(events(b, "done")) == 6)
    assert len(list(b._tmp.glob("*.png"))) <= 3 + 1       # the kept previews plus the original
    b._close()


# ---- drop

def test_drop_path_reads_the_pywebview_event():
    ev = {"dataTransfer": {"files": [{"name": "a.heic", "pywebviewFullPath": "/p/a.heic"}]}}
    assert bridge.drop_path(ev) == "/p/a.heic"
    assert bridge.drop_path({"dataTransfer": {"files": [{"name": "a"}]}}) is None
    assert bridge.drop_path({}) is None and bridge.drop_path(None) is None
