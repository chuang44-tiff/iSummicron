"""StubBridge scheduler under hostile timing (roadmap section 6.1)."""
from __future__ import annotations

import threading
import time

import pytest
from _s36_adv import events, make_bridge, req, wait_for


def _idle(b):
    return b._running is None and b._pending_preview is None and b._pending_view is None and not b._protected


def _terminal(b):
    out: dict[str, list[str]] = {}
    for e in events(b):
        if e["type"] in ("done", "cancelled", "error"):
            out.setdefault(e["jobId"], []).append(e["type"])
    return out


def test_rapid_taps_50_in_1s_leave_one_result_and_newest_wins(tmp_path):
    b, iid = make_bridge(tmp_path, scale=0.02)
    try:
        ids = []
        t0 = time.monotonic()
        for k in range(50):
            ids.append(b.startPreview(req(iid, focusXY=[0.4 + k * 1e-4, 0.4]))["jobId"])
            time.sleep(0.018)
        if time.monotonic() - t0 >= 1.5:
            # the finally below still runs b._close() on skip
            pytest.skip("machine too slow to issue 50 taps in 1 s, so the premise does not hold")
        assert wait_for(lambda: _idle(b) and events(b, "done"), 30)
        time.sleep(0.3)
        assert [e["jobId"] for e in events(b, "done")] == [ids[-1]]
        cancelled = {e["jobId"] for e in events(b, "cancelled")}
        assert set(ids[:-1]) <= cancelled and ids[-1] not in cancelled
    finally:
        b._close()


def test_burst_with_zero_delay_still_one_result(tmp_path):
    b, iid = make_bridge(tmp_path, scale=0.02)
    try:
        ids = [b.startPreview(req(iid))["jobId"] for _ in range(50)]
        assert wait_for(lambda: _idle(b) and events(b, "done"), 30)
        time.sleep(0.3)
        assert [e["jobId"] for e in events(b, "done")] == [ids[-1]]
    finally:
        b._close()


def test_concurrent_taps_from_many_threads_one_result(tmp_path):
    b, iid = make_bridge(tmp_path, scale=0.02)
    try:
        got: list[str] = []
        lock = threading.Lock()

        def tap():
            for _ in range(10):
                j = b.startPreview(req(iid))["jobId"]
                with lock:
                    got.append(j)

        ts = [threading.Thread(target=tap) for _ in range(5)]
        [t.start() for t in ts]
        [t.join() for t in ts]
        assert wait_for(lambda: _idle(b) and events(b, "done"), 30)
        time.sleep(0.3)
        assert len(events(b, "done")) == 1
        term = _terminal(b)
        assert all(j in term for j in got), "every job must end with exactly one terminal event"
    finally:
        b._close()


def test_preview_storm_never_cancels_a_protected_export(tmp_path):
    b, iid = make_bridge(tmp_path, scale=0.05)
    try:
        ex = b.startFullSize(req(iid, size="full", forExport=True))["jobId"]
        assert wait_for(lambda: b._running is not None and b._running.id == ex)
        for _ in range(30):
            b.startPreview(req(iid))
            b.startFullSize(req(iid, size="full"))  # an unprotected view storm too
        assert not b._jobs[ex].token.is_set()
        assert wait_for(lambda: any(e["type"] == "done" and e["jobId"] == ex for e in events(b)), 30)
        assert ex not in {e["jobId"] for e in events(b, "cancelled")}
        assert not any(e["type"] == "progress" and e["jobId"] == ex and e["stopping"] for e in events(b))
    finally:
        b._close()


@pytest.mark.parametrize("jid", ["nope", "", None, 123, 1.5])
def test_cancel_and_protect_of_unknown_job_is_a_quiet_no_op(tmp_path, jid):
    b, _ = make_bridge(tmp_path)
    try:
        n = len(events(b))
        assert b.cancel(jid) is None
        assert b.protect(jid) == {"ok": False}
        assert len(events(b)) == n
    finally:
        b._close()


def test_cancel_of_a_finished_job_emits_nothing(tmp_path):
    b, iid = make_bridge(tmp_path, scale=0.01)
    try:
        j = b.startPreview(req(iid))["jobId"]
        assert wait_for(lambda: any(e["type"] == "done" for e in events(b)))
        wait_for(lambda: _idle(b))
        n = len(events(b))
        assert b.cancel(j) is None and b.cancel(j) is None
        time.sleep(0.1)
        assert len(events(b)) == n
    finally:
        b._close()


def test_export_preempting_preview_requeues_it_and_it_runs_after(tmp_path):
    b, iid = make_bridge(tmp_path, scale=0.1)
    try:
        pv = b.startPreview(req(iid))["jobId"]
        assert wait_for(lambda: b._running is not None and b._running.id == pv)
        ex = b.startFullSize(req(iid, size="full", forExport=True))["jobId"]
        assert wait_for(lambda: len(events(b, "done")) == 2, 30)
        assert [e["jobId"] for e in events(b, "done")] == [ex, pv]
    finally:
        b._close()


def test_requeued_preview_gets_no_cancelled_before_its_done(tmp_path):
    b, iid = make_bridge(tmp_path, scale=0.1, profile="slow")
    try:
        pv = b.startPreview(req(iid))["jobId"]
        assert wait_for(lambda: b._running is not None and b._running.id == pv)
        b.startFullSize(req(iid, size="full", forExport=True))
        assert wait_for(lambda: len(events(b, "done")) == 2, 30)
        assert _terminal(b)[pv] == ["done"], _terminal(b)[pv]
    finally:
        b._close()


def test_preempted_preview_superseded_by_a_new_tap_never_delivers_done(tmp_path):
    """Second half of the same bug: P1 pre-empted by an export, P2 tapped during it."""
    b, iid = make_bridge(tmp_path, scale=0.1, profile="slow")
    try:
        p1 = b.startPreview(req(iid))["jobId"]
        assert wait_for(lambda: b._running is not None and b._running.id == p1)
        ex = b.startFullSize(req(iid, size="full", forExport=True))["jobId"]
        assert wait_for(lambda: b._running is not None and b._running.id == ex)
        p2 = b.startPreview(req(iid))["jobId"]
        assert wait_for(lambda: any(e["type"] == "done" and e["jobId"] == p2 for e in events(b)), 30)
        term = _terminal(b)
        assert term[ex] == ["done"] and term[p2] == ["done"]
        assert "done" not in term[p1]
    finally:
        b._close()


def test_protected_queued_view_is_not_dropped_by_a_newer_view(tmp_path):
    b, iid = make_bridge(tmp_path, scale=0.1, profile="slow")
    try:
        b.startPreview(req(iid))
        assert wait_for(lambda: b._running is not None)
        v1 = b.startFullSize(req(iid, size="full"))["jobId"]
        assert b.protect(v1) == {"ok": True}
        b.startFullSize(req(iid, size="full", focusXY=[0.8, 0.7]))
        assert wait_for(lambda: _idle(b) and len(events(b, "done")) >= 2, 30)
        time.sleep(0.3)
        assert _terminal(b)[v1] == ["done"], _terminal(b)[v1]
    finally:
        b._close()


def test_cancel_during_stall_prelude_stopping_then_cancelled_no_done(tmp_path):
    b, iid = make_bridge(tmp_path, scale=0.05, profile="stall")
    try:
        j = b.startPreview(req(iid))["jobId"]
        assert wait_for(lambda: b._running is not None and b._running.id == j)
        time.sleep(0.05)
        t0 = time.monotonic()
        b.cancel(j)
        stop = [e for e in events(b, "progress") if e["jobId"] == j and e["stopping"]]
        assert stop, "stopping must be announced at once"
        assert time.monotonic() - t0 < 0.1
        assert wait_for(lambda: _terminal(b).get(j), 10)
        time.sleep(0.2)
        assert _terminal(b)[j] == ["cancelled"]
        # the prelude is not interruptible: no blur step after the cancel
        after = [e for e in events(b, "progress") if e["jobId"] == j and e["stage"] == "blur"]
        assert not after
    finally:
        b._close()


@pytest.mark.parametrize("phase", ["prelude", "blur", "tail"])
def test_no_done_after_cancel_in_any_phase(tmp_path, phase):
    b, iid = make_bridge(tmp_path, scale=0.05, profile="slow")
    stage = {"prelude": "read-photo", "blur": "blur", "tail": "finish"}[phase]
    entered, release = threading.Event(), threading.Event()
    orig_wait = b._wait

    def gated_wait(job, seconds, interruptible):
        # Hold the job inside the target stage until the test has cancelled it, so the
        # test never has to catch a transient stage by polling.
        if job.last[0] == stage and not entered.is_set():
            entered.set()
            release.wait(20)
        orig_wait(job, seconds, interruptible)

    b._wait = gated_wait
    try:
        j = b.startPreview(req(iid))["jobId"]
        assert entered.wait(20), f"job never reached stage {stage}"
        assert b._running is not None and b._running.id == j and b._running.last[0] == stage
        b.cancel(j)
        release.set()
        assert wait_for(lambda: _terminal(b).get(j), 20)
        time.sleep(0.2)
        assert _terminal(b)[j] == ["cancelled"]
    finally:
        release.set()
        b._close()


def test_cancel_queued_export_never_runs(tmp_path):
    b, iid = make_bridge(tmp_path, scale=0.05)
    try:
        e1 = b.startFullSize(req(iid, size="full", forExport=True))["jobId"]
        assert wait_for(lambda: b._running is not None and b._running.id == e1)
        e2 = b.startFullSize(req(iid, size="full", forExport=True, focusXY=[0.8, 0.7]))["jobId"]
        b.cancel(e2)
        assert wait_for(lambda: _idle(b), 30)
        time.sleep(0.2)
        assert _terminal(b)[e2] == ["cancelled"]
        assert not [e for e in events(b, "progress") if e["jobId"] == e2 and not e["stopping"]]
    finally:
        b._close()


def test_no_thread_leak_after_many_jobs_and_worker_exits_on_close(tmp_path):
    b, iid = make_bridge(tmp_path, scale=0.002)
    try:
        base = threading.active_count()
        for k in range(60):
            b.startPreview(req(iid, focusXY=[0.4 + (k % 3) * 0.2, 0.4]))
            if k % 7 == 0:
                b.startFullSize(req(iid, size="full", forExport=bool(k % 2)))
            time.sleep(0.005)
        assert wait_for(lambda: _idle(b), 60)
        assert threading.active_count() <= base
    finally:
        b._close()
    b._worker.join(timeout=5)
    assert not b._worker.is_alive()


def test_close_during_a_running_job_stops_the_worker(tmp_path):
    b, iid = make_bridge(tmp_path, scale=0.02)
    b.startPreview(req(iid))
    assert wait_for(lambda: b._running is not None)
    b._close()
    b._worker.join(timeout=10)
    assert not b._worker.is_alive()


def test_many_bridges_closed_leave_no_worker_threads(tmp_path):
    bs = []
    for k in range(8):
        b, iid = make_bridge(tmp_path / f"b{k}", scale=0.01)
        b.startPreview(req(iid))
        bs.append(b)
    for b in bs:
        b._close()
    for b in bs:
        b._worker.join(timeout=10)
        assert not b._worker.is_alive()


def test_stub_crash_in_run_reports_error_and_worker_survives(tmp_path):
    b, iid = make_bridge(tmp_path, scale=0.01)
    try:
        real = b._run
        calls = {"n": 0}

        class LeicaPathError(Exception):
            pass

        def boom(job):
            calls["n"] += 1
            if calls["n"] == 1:
                raise LeicaPathError("/" + "Users/someone/Leica/summicron.heic\nTraceback (most recent call last)")
            return real(job)

        b._run = boom
        j1 = b.startPreview(req(iid))["jobId"]
        assert wait_for(lambda: any(e["type"] == "error" for e in events(b)))
        err = events(b, "error")[0]
        assert err["jobId"] == j1 and err["kind"] == "internal" and err["exc"] == "Error"
        j2 = b.startPreview(req(iid))["jobId"]
        assert wait_for(lambda: any(e["type"] == "done" and e["jobId"] == j2 for e in events(b)))
    finally:
        b._close()
