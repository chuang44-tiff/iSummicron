"""Every call and event of the bridge contract exists on the stub with the right keys."""
import json

from _s36_helpers import events, make_bridge, wait_for

from summicron.gui import bridge

CALLS = {"chooseImage", "openImage", "focusInfo", "listLenses", "startPreview", "startFullSize", "protect",
         "fullSizeRegion", "saveFullSize", "cancel", "revealInFinder"}
STUB_ONLY = {"stubInfo", "debugForce", "debugState", "uiReady", "attach_window"}


def test_public_surface_is_exactly_the_contract(tmp_path):
    b, _ = make_bridge(tmp_path)
    public = {n for n in dir(b) if not n.startswith("_") and callable(getattr(b, n))}
    assert public == CALLS | STUB_ONLY
    # no public data attributes (pywebview would walk them)
    assert not [n for n in dir(b) if not n.startswith("_") and not callable(getattr(b, n))]
    assert bridge.CONTRACT_VERSION == 1
    b._close()


def test_calls_return_contract_keys(tmp_path):
    b, iid = make_bridge(tmp_path)
    o = b.openImage("demo:christmas")
    assert {"imageId", "name", "w", "h", "hasDepth", "originalUrl"} <= set(o)
    assert "stripCells" not in o
    assert set(b.focusInfo(iid, 0.1, 0.1)) == {"depthM", "snapXY"}
    rows = b.listLenses()
    assert rows and {"id", "name", "focalMm", "fNumber", "citation", "line1", "line2", "apertureAssumed", "stripUrl"} == set(rows[0])
    assert all(r["stripUrl"] is None for r in rows)
    assert b.openImage("demo:kitchen")["originalUrl"].startswith("/img/")
    assert b.protect("nope") == {"ok": False}
    assert b.cancel("nope") is None
    assert "error" in b.fullSizeRegion("nope", 0, 0, 4, 4)
    b._close()


def test_events_have_contract_keys(tmp_path):
    b, iid = make_bridge(tmp_path)
    jid = b.startPreview({"imageId": iid, "lensId": "35", "focusXY": [0.4, 0.4]})["jobId"]
    assert wait_for(lambda: any(e["type"] == "done" for e in events(b)))
    prog = [e for e in events(b, "progress") if e["jobId"] == jid]
    assert prog and {"jobId", "stage", "step", "steps", "elapsedS", "stopping"} <= set(prog[0])
    assert {e["stage"] for e in prog} <= {"read-photo", "read-depth", "load-lens", "prepare", "blur", "finish", "save", "other"}
    assert any(e["stage"] == "blur" and e["steps"] == 11 for e in prog)
    note = events(b, "note")[0]
    assert {"jobId", "code", "params"} <= set(note)
    done = events(b, "done")[-1]
    assert {"jobId", "kind", "imageUrl", "w", "h", "scale", "anchorM", "settings", "reducedBy", "unmapped",
            "elapsedS"} <= set(done)
    assert set(done["settings"]) == {"depth", "hdr", "toneMatched", "engine", "edgeLights"}
    assert done["kind"] == "preview"
    json.dumps(list(b._sent))  # all payloads are JSON
    b._close()


def test_fullsize_region_and_error_event(tmp_path):
    b, iid = make_bridge(tmp_path)
    jid = b.startFullSize({"imageId": iid, "lensId": "35", "focusXY": [0.4, 0.4], "size": "full", "exact": False,
                           "forExport": False})["jobId"]
    assert wait_for(lambda: any(e["type"] == "done" and e["jobId"] == jid for e in events(b)))
    r = b.fullSizeRegion(jid, 10, 10, 64, 64)
    assert r["url"].startswith("/img/")
    b.debugForce("err-internal")
    j2 = b.startPreview({"imageId": iid, "lensId": "35", "focusXY": [0.4, 0.4]})["jobId"]
    assert wait_for(lambda: any(e["type"] == "error" and e["jobId"] == j2 for e in events(b)))
    err = [e for e in events(b, "error") if e["jobId"] == j2][0]
    assert {"jobId", "kind", "suggestionPx", "exc"} <= set(err) and err["kind"] == "internal"
    b._close()


def test_every_test_panel_state_is_accepted(tmp_path):
    b, _ = make_bridge(tmp_path)
    for s in bridge.STATES:
        assert b.debugForce(s)["ok"] is True
    assert b.debugForce("bogus")["ok"] is False
    b._close()
