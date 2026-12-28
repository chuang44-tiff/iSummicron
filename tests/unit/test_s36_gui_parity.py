"""StubBridge vs RealBridge: the same calls, the same event names and the same keys (contract version 1)."""
import pytest
from _s36_helpers import FakePool, events, make_assets, make_real, wait_for

from summicron.gui import bridge

CONTRACT_CALLS = {"chooseImage", "openImage", "focusInfo", "listLenses", "startPreview", "startFullSize", "protect",
                  "fullSizeRegion", "saveFullSize", "cancel", "revealInFinder"}
STUB_ONLY = {"uiReady", "stubInfo", "debugForce", "debugState"}
OPTIONAL_KEYS = {"demoNoFull", "engine"}   # "engine": optional on progress events, the demo sends none


def _pub(obj):
    return {n for n in dir(obj) if not n.startswith("_") and callable(getattr(obj, n))}


def _req(iid, **kw):
    return {"imageId": iid, "lensId": "35", "focusXY": [0.4, 0.4], **kw}


def _both(tmp_path, monkeypatch):
    stub = bridge.StubBridge(make_assets(tmp_path / "assets"), time_scale=0.01, dialogs={"save": lambda n: str(tmp_path / n)})
    s_open = stub.openImage("demo:kitchen")
    real, _, r_open = make_real(tmp_path, monkeypatch, pool=FakePool(shape=(240, 320)), size=(240, 320),
                                dialogs={"save": lambda n: str(tmp_path / ("r-" + n))})
    return stub, s_open, real, r_open


def test_public_surface_matches_the_contract():
    assert CONTRACT_CALLS <= _pub(bridge.StubBridge) and CONTRACT_CALLS <= _pub(bridge.RealBridge)
    assert _pub(bridge.RealBridge) - CONTRACT_CALLS == {"attach_window"}
    assert _pub(bridge.StubBridge) - CONTRACT_CALLS - STUB_ONLY == {"attach_window"}
    assert bridge.CONTRACT_VERSION == 1


def test_return_shapes_and_events_have_equal_keys(tmp_path, monkeypatch):
    stub, so, real, ro = _both(tmp_path, monkeypatch)
    try:
        assert set(so) == set(ro)
        assert set(stub.focusInfo(so["imageId"], 0.4, 0.4)) == set(real.focusInfo(ro["imageId"], 0.4, 0.4))
        sl, rl = stub.listLenses(), real.listLenses()
        assert [set(x) for x in sl] == [set(x) for x in rl]
        for b, o in ((stub, so), (real, ro)):
            b.startPreview(_req(o["imageId"]))
            assert wait_for(lambda b=b: events(b, "done"))
            jid = b.startFullSize(_req(o["imageId"], size="full", exact=False, forExport=True))["jobId"]
            assert wait_for(lambda b=b: len(events(b, "done")) == 2)
        keys = {}
        for name, b in (("stub", stub), ("real", real)):
            ev = events(b)
            keys[name] = {}
            for e in ev:
                keys[name].setdefault(e["type"], set()).update(set(e) - OPTIONAL_KEYS)
            keys[name]["done_kinds"] = {e["kind"] for e in events(b, "done")}
        assert keys["stub"]["progress"] == keys["real"]["progress"]
        assert keys["stub"]["done"] == keys["real"]["done"]
        assert keys["stub"]["done_kinds"] == keys["real"]["done_kinds"] == {"preview", "fullsize"}
        assert keys["real"].keys() <= keys["stub"].keys()
        assert set(stub.fullSizeRegion(events(stub, "done")[-1]["jobId"], 0, 0, 32, 32)) == \
            set(real.fullSizeRegion(events(real, "done")[-1]["jobId"], 0, 0, 32, 32)) == {"url"}
        s_save = stub.saveFullSize(events(stub, "done")[-1]["jobId"])
        r_save = real.saveFullSize(events(real, "done")[-1]["jobId"])
        assert set(s_save) == set(r_save) == {"path"}
        assert stub.protect("nope") == real.protect("nope") == {"ok": False}
        assert stub.cancel("nope") is None and real.cancel("nope") is None
    finally:
        stub._close()
        real._close()


@pytest.mark.parametrize("call,args", [
    ("openImage", (None,)), ("focusInfo", ("img-1", "a", 0.1)), ("startPreview", (None,)),
    ("startPreview", ({"imageId": "img-1", "lensId": "35", "focusXY": [2, 2]},)),
    ("startPreview", ({"imageId": "img-1", "lensId": "zz", "focusXY": [0.5, 0.5]},)),
    ("startFullSize", ({"imageId": "img-1", "lensId": "35", "focusXY": [0.5, 0.5], "size": 100},)),
    ("fullSizeRegion", ("nope", 0, 0, 1, 1)), ("fullSizeRegion", (1, float("nan"), 0, 1, 1)),
    ("saveFullSize", ("nope",)),
])
def test_malformed_calls_answer_bad_input_alike(tmp_path, monkeypatch, call, args):
    stub, _, real, _ = _both(tmp_path, monkeypatch)
    try:
        a, c = getattr(stub, call)(*args), getattr(real, call)(*args)
        if call == "openImage":                # the stub answers a demo path; both refuse a non-string
            assert a == c == {"error": "bad-input"} or a.get("imageId")
        else:
            assert a == c
    finally:
        stub._close()
        real._close()


def test_error_event_keys_equal(tmp_path, monkeypatch):
    stub, so, _, _ = _both(tmp_path, monkeypatch)
    real, _, ro = make_real(tmp_path, monkeypatch, size=(240, 320), pool=FakePool(
        result={"status": "error", "error": {"kind": "memory", "suggestionPx": 4096, "exc": "MemoryBudgetError"}}))
    try:
        stub.debugForce("err-memory")
        stub.startFullSize(_req(so["imageId"], size="full", exact=False, forExport=False))
        real.startFullSize(_req(ro["imageId"], size="full", exact=False, forExport=False))
        assert wait_for(lambda: events(stub, "error") and events(real, "error"))
        s, r = events(stub, "error")[0], events(real, "error")[0]
        assert set(s) == set(r) and (s["kind"], s["suggestionPx"]) == (r["kind"], r["suggestionPx"])
    finally:
        stub._close()
        real._close()
