"""RenderPool with a fake job_fn (no renders). Real spawn children, event waits, generous timeouts."""
from __future__ import annotations

import os
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from summicron.gui.worker import RenderPool

FAKE = "summicron.gui.worker:fake_job_for_tests"
T = 120  # generous: a spawn child imports numpy/PIL on a loaded machine


def _req(tmp_path: Path, name: str = "o.png", **fake) -> dict:
    return {"image_path": "x.heic", "lens_id": "35", "focus_xy": [0.4, 0.4], "downres": 2048,
            "engine": "tiled", "out_png": str(tmp_path / name), "fake": fake}


def _pool(**kw) -> RenderPool:
    kw.setdefault("job_fn", FAKE)
    return RenderPool(**kw)


def _wait_file(p: Path, timeout: float = T) -> None:
    t0 = time.monotonic()
    while not p.exists():
        assert time.monotonic() - t0 < timeout, f"{p} never appeared"
        time.sleep(0.02)


def _no_leftovers(tmp_path: Path, keep: set[str] = frozenset()) -> None:
    left = [p.name for p in tmp_path.iterdir() if p.name not in keep]
    assert left == [], left


def _children(pid: int) -> list[int]:
    psutil = pytest.importorskip("psutil")  # dev-only; the public CI install does not carry it
    return [c.pid for c in psutil.Process(os.getpid()).children(recursive=True) if c.pid == pid]


def _gone(pid: int, timeout: float = 30) -> bool:
    psutil = pytest.importorskip("psutil")
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        try:
            if psutil.Process(pid).status() == psutil.STATUS_ZOMBIE:
                return False
        except psutil.NoSuchProcess:
            return True
        time.sleep(0.05)
    return False


def test_done_round_trip_png_byte_equal(tmp_path):
    from summicron.gui.bridge import decode_png

    expect = (np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3) * 3) % 251
    with _pool() as pool:
        req = _req(tmp_path)
        res = pool.run(req, lambda s: None)
    assert res["status"] == "done"
    assert (res["w"], res["h"], res["scale"]) == (8, 6, 1.0)
    assert res["meta"]["settings"]["engine"] == "tiled"
    got = decode_png((tmp_path / "o.png").read_bytes())
    assert got.shape == expect.shape and np.array_equal(got, expect)
    _no_leftovers(tmp_path, {"o.png"})


def test_lines_forwarded_in_order(tmp_path):
    lines = [f"line {i}" for i in range(200)]
    got: list[str] = []
    with _pool() as pool:
        res = pool.run(_req(tmp_path, lines=lines), got.append)
    assert res["status"] == "done"
    assert got == lines


def test_exception_mapped_in_child(tmp_path):
    with _pool() as pool:
        res = pool.run(_req(tmp_path, mode="raise"), lambda s: None)
        assert res["status"] == "error"
        assert res["error"] == {"kind": "internal", "suggestionPx": None, "exc": "RuntimeError"}
        # the child survives a mapped exception
        assert pool.run(_req(tmp_path), lambda s: None)["status"] == "done"


def test_cooperative_cancel(tmp_path):
    hold = tmp_path / "hold"
    pool = _pool(grace_s=60.0)
    try:
        out: list[dict] = []
        th = threading.Thread(target=lambda: out.append(pool.run(_req(tmp_path, mode="coop", hold_file=str(hold)),
                                                                lambda s: None)))
        th.start()
        _wait_file(hold)
        pid = pool.pid
        pool.cancel()
        th.join(T)
        assert out == [{"status": "cancelled"}]
        assert pool.pid == pid  # no kill: the token was honoured
        assert pool.run(_req(tmp_path, "n.png"), lambda s: None)["status"] == "done"
    finally:
        pool.close()
    _no_leftovers(tmp_path, {"hold", "n.png"})


def test_stalled_child_killed_after_grace_then_respawn(tmp_path):
    hold = tmp_path / "hold"
    pool = _pool(grace_s=0.5)
    try:
        out: list[dict] = []
        th = threading.Thread(target=lambda: out.append(pool.run(_req(tmp_path, mode="stall", hold_file=str(hold)),
                                                                lambda s: None)))
        th.start()
        _wait_file(hold)
        old = pool.pid
        pool.cancel()
        th.join(T)
        assert out == [{"status": "cancelled"}]
        assert pool.pid != old
        assert _gone(old)
        assert pool.run(_req(tmp_path, "n.png"), lambda s: None)["status"] == "done"
    finally:
        pool.close()
    _no_leftovers(tmp_path, {"hold", "n.png"})


def test_sigkill_crash_is_worker_died_then_respawn(tmp_path):
    pool = _pool()
    try:
        old = pool.pid
        res = pool.run(_req(tmp_path, mode="die"), lambda s: None)
        assert res == {"status": "error", "error": {"kind": "internal", "suggestionPx": None, "exc": "WorkerDied"}}
        assert pool.pid != old
        assert _gone(old)
        assert pool.run(_req(tmp_path, "n.png"), lambda s: None)["status"] == "done"
    finally:
        pool.close()
    _no_leftovers(tmp_path, {"n.png"})


def test_recycle_after_n_jobs_changes_pid(tmp_path):
    pool = _pool(recycle_every=2)
    try:
        pids = [pool.run(_req(tmp_path, f"{i}.png"), lambda s: None)["pid"] for i in range(5)]
        first = pool.pid
    finally:
        pool.close()
    assert pids[0] == pids[1] != pids[2]
    assert pids[2] == pids[3] != pids[4]
    assert len(set(pids)) == 3
    # job 5 is the first job of generation 3, and no job has run on the child spawned after it
    assert first == pids[4]


def test_close_idempotent_no_zombie_no_temp(tmp_path):
    psutil = pytest.importorskip("psutil")
    pool = _pool(recycle_every=1)
    pool.run(_req(tmp_path), lambda s: None)  # recycles: old child is reaped off-thread
    pids = [pool.pid]
    pool.close()
    pool.close()
    assert all(_gone(p) for p in pids)
    assert [c for c in psutil.Process(os.getpid()).children(recursive=True) if c.status() == psutil.STATUS_ZOMBIE] == []
    _no_leftovers(tmp_path, {"o.png"})


def test_import_is_light():
    import subprocess
    import sys

    code = ("import sys, summicron.gui.worker; "
            "bad=[m for m in ('webview','numpy','PIL','summicron.render.convolve') if m in sys.modules]; "
            "print(bad)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=T)
    assert out.stdout.strip() == "[]", out.stdout + out.stderr


def test_real_job_never_sets_forbidden_options():
    """AST check (whitespace-proof): the RenderOptions call uses only the allowed keywords, and no name,
    attribute, keyword or string in render_job mentions the forbidden options."""
    import ast
    import inspect
    import textwrap

    from summicron.gui import worker

    tree = ast.parse(textwrap.dedent(inspect.getsource(worker.render_job)))
    calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)
             and getattr(n.func, "id", getattr(n.func, "attr", None)) == "RenderOptions"]
    assert len(calls) == 1
    kws = {k.arg for k in calls[0].keywords}
    assert None not in kws                                   # no **kwargs smuggling
    assert kws == {"image_path", "tensor_path", "focus_xy", "downres", "engine", "save", "edge_lights"}
    seen = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Name):
            seen.add(n.id)
        elif isinstance(n, ast.Attribute):
            seen.add(n.attr)
        elif isinstance(n, ast.keyword) and n.arg:
            seen.add(n.arg)
        elif isinstance(n, ast.Constant) and isinstance(n.value, str):
            seen.update(n.value.replace("=", " ").replace(",", " ").split())
    for forbidden in ("lens", "bright_stamp", "bright_stamp_gain", "canonical_bench", "front_focus"):
        assert forbidden not in seen, forbidden
