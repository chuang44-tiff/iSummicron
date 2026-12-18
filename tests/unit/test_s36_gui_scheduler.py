"""Stub scheduler: newest preview wins, a preview never stops a protected export."""
from _s36_helpers import events, make_bridge, wait_for


def _req(iid, **kw):
    return {"imageId": iid, "lensId": "35", "focusXY": [0.4, 0.4], **kw}


def test_newest_preview_wins(tmp_path):
    b, iid = make_bridge(tmp_path, scale=0.02)
    ids = [b.startPreview(_req(iid))["jobId"] for _ in range(10)]
    assert wait_for(lambda: any(e["type"] == "done" for e in events(b)))
    wait_for(lambda: b._running is None and b._pending_preview is None)
    done = [e["jobId"] for e in events(b, "done")]
    cancelled = {e["jobId"] for e in events(b, "cancelled")}
    assert done == [ids[-1]]
    assert set(ids[:-1]) <= cancelled
    b._close()


def test_preview_never_stops_a_protected_export(tmp_path):
    b, iid = make_bridge(tmp_path, scale=0.02)
    ex = b.startFullSize(_req(iid, size="full", exact=False, forExport=True))["jobId"]
    assert wait_for(lambda: b._running is not None and b._running.id == ex)
    token = b._jobs[ex].token
    pv = [b.startPreview(_req(iid))["jobId"] for _ in range(10)]
    assert wait_for(lambda: any(e["type"] == "done" and e["jobId"] == pv[-1] for e in events(b)))
    order = [e["jobId"] for e in events(b, "done")]
    assert order == [ex, pv[-1]]
    assert not token.is_set()
    b._close()


def test_export_preempts_preview_which_runs_after(tmp_path):
    b, iid = make_bridge(tmp_path, scale=0.02)
    pv = b.startPreview(_req(iid))["jobId"]
    assert wait_for(lambda: b._running is not None and b._running.id == pv)
    ex = b.startFullSize(_req(iid, size="full", exact=False, forExport=True))["jobId"]
    assert wait_for(lambda: len([e for e in events(b, "done")]) == 2)
    assert [e["jobId"] for e in events(b, "done")] == [ex, pv]
    b._close()


def test_protect_adopts_a_running_view_and_ended_job_is_not_ok(tmp_path):
    b, iid = make_bridge(tmp_path, scale=0.02)
    v = b.startFullSize(_req(iid, size="full", exact=False, forExport=False))["jobId"]
    assert wait_for(lambda: b._running is not None and b._running.id == v)
    assert b.protect(v) == {"ok": True}
    b.startPreview(_req(iid))
    assert wait_for(lambda: any(e["type"] == "done" and e["jobId"] == v for e in events(b)))
    assert b.protect(v) == {"ok": False}
    b._close()


def test_cancel_export_in_prelude_announces_stopping_then_cancelled(tmp_path):
    b, iid = make_bridge(tmp_path, scale=0.05)
    ex = b.startFullSize(_req(iid, size="full", exact=False, forExport=True))["jobId"]
    assert wait_for(lambda: b._running is not None)
    b.cancel(ex)
    assert any(e["type"] == "progress" and e["stopping"] for e in events(b))
    assert wait_for(lambda: any(e["type"] == "cancelled" and e["jobId"] == ex for e in events(b)))
    assert not [e for e in events(b, "done") if e["jobId"] == ex]
    b._close()


def test_no_stopping_notice_after_a_jobs_end_event(tmp_path):
    """A late 'stopping' progress for a finished job was adopted by the page's next run (stuck 'Full size: stopping')."""
    b, iid = make_bridge(tmp_path, scale=0.02)
    b.debugForce("err-memory")
    v = b.startFullSize(_req(iid, size="full", exact=False, forExport=False))["jobId"]
    assert wait_for(lambda: any(e["type"] == "error" and e["jobId"] == v for e in events(b)))
    b.startFullSize(_req(iid, size=4096, exact=False, forExport=False))  # the page's reduced rerun
    assert wait_for(lambda: len(events(b, "done")) == 1)
    ev = events(b)
    end = next(i for i, e in enumerate(ev) if e["type"] == "error" and e["jobId"] == v)
    assert not [e for e in ev[end + 1:] if e["type"] == "progress" and e["jobId"] == v]
    before = len(events(b))
    b._announce_stopping(b._jobs[v])  # direct: a terminal job stays silent
    assert len(events(b)) == before
    b._close()
