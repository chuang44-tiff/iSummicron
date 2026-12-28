"""GUI render worker: a recycled spawn-subprocess pool (one child, one job at a time).

* The parent holds no render arrays. The child renders, writes a lossless PNG to ``out_png``
  (temp name + ``os.replace``) and sends back a small JSON-safe dict.
* Cancel: set the token; if the child has not finished ``grace_s`` later it is killed and
  replaced. A crash (child dies) is ``{status: "error", error: {kind: "internal", ... "WorkerDied"}}``.
* The child is replaced after ``recycle_every`` finished jobs (the render stack leaks
  native memory). The replacement is spawned eagerly; the old one is reaped off-thread.

Module level imports are stdlib only: the spawned child imports this module first and must stay
cheap and ``webview``-free. Everything heavy is imported inside functions.
"""
from __future__ import annotations

import contextlib
import importlib
import multiprocessing as mp
import os
import re
import threading
import time
from collections.abc import Callable
from pathlib import Path

DEFAULT_JOB_FN = f"{__name__}:render_job"
_READY_TIMEOUT_S = 180.0
_POLL_S = 0.05
# On a Mac with this much memory or less, the render child starts with malloc's large-block cache off.
# With the packaged app's Python (built against a newer macOS SDK than the dev one, the likely
# difference) malloc keeps freed large blocks resident and dirty, and the pressure-relief call does
# not return them. A full-size gpu render there peaked at 12.9 GiB footprint with the cache and 7.8
# without, and took about a quarter longer without. Larger Macs keep the cache and the speed. A
# value the user set wins. malloc reads the variable when a process starts. Other systems ignore it.
_SMALL_MAC_UP_TO_GIB = 24
_CHILD_ENV = {"MallocLargeCache": "0"}
_WORKER_DIED = {"kind": "internal", "suggestionPx": None, "exc": "WorkerDied"}
# The one structured line of a job that asked for the gpu: "@engine:gpu" or "@engine:tiled:<reason>".
# It is for the bridge, never for the page; no renderer line starts like this.
ENGINE_LINE = "@engine:"


# --------------------------------------------------------------------------- child side


class _Token:
    """Read-only view of the shared cancel event (the renderer only calls ``is_set``)."""

    def __init__(self, ev) -> None:
        self._ev = ev

    def is_set(self) -> bool:
        return bool(self._ev.is_set())


def _resolve(spec: str) -> Callable:
    mod, _, attr = spec.partition(":")
    return getattr(importlib.import_module(mod), attr)


def _small_mac() -> bool:
    """Whether this Mac has ``_SMALL_MAC_UP_TO_GIB`` of memory or less; yes when it cannot be read.
    Only the parent calls this."""
    try:
        from summicron.gui import _core

        ram = _core.physical_memory_bytes()
    except Exception:  # noqa: BLE001  (no reading is no reason to stop the render)
        return True
    return ram <= _SMALL_MAC_UP_TO_GIB * 1024**3


@contextlib.contextmanager
def _child_env():
    """On a small Mac, ``_CHILD_ENV`` in ``os.environ`` while a child is started, then the parent's own again."""
    want = _CHILD_ENV if _small_mac() else {}
    added = [k for k in want if k not in os.environ]
    for k in added:
        os.environ[k] = _CHILD_ENV[k]
    try:
        yield
    finally:
        for k in added:
            os.environ.pop(k, None)


def _autorelease_pool():
    try:
        import objc  # type: ignore

        return objc.autorelease_pool()
    except Exception:  # noqa: BLE001 - not macOS / no pyobjc
        return contextlib.nullcontext()


def _child_main(conn, cancel_ev, job_fn: str) -> None:
    """Child loop. Messages in: ``("job", req)`` / ``("exit",)``. Out: ``("ready", pid)``,
    ``("line", str)``, ``("result", dict)``."""
    from summicron.gui.messages import map_exception

    try:
        fn = _resolve(job_fn)
    except Exception as exc:  # noqa: BLE001
        fn, boot_err = None, map_exception(exc)
    else:
        boot_err = None
    token = _Token(cancel_ev)
    conn.send(("ready", os.getpid()))

    def on_line(line: str) -> None:
        conn.send(("line", str(line)))

    while True:
        try:
            msg = conn.recv()
        except (EOFError, OSError):
            return
        if msg[0] == "exit":
            return
        req = msg[1]
        if fn is None:
            conn.send(("result", {"status": "error", "error": boot_err}))
            continue
        try:
            with _autorelease_pool():
                res = fn(req, on_line, token)
        except BaseException as exc:  # noqa: BLE001 - mapped in the child, str(exc) never read
            res = {"status": "error", "error": map_exception(exc)}
        conn.send(("result", res))


def write_png_atomic(arr, out_png: str) -> None:
    """``encode_png`` the (H, W, 3) uint8 array to a temp name next to ``out_png``, then ``os.replace``."""
    from summicron.gui.bridge import encode_png

    tmp = f"{out_png}.{os.getpid()}.part"
    try:
        with open(tmp, "wb") as fh:
            fh.write(encode_png(arr))
        os.replace(tmp, out_png)
    finally:
        with contextlib.suppress(OSError):
            os.unlink(tmp)


def _source_long_edge(path: str) -> int | None:
    try:
        import pillow_heif

        pillow_heif.register_heif_opener()
    except Exception:  # noqa: BLE001
        pass
    try:
        from PIL import Image

        with Image.open(path) as im:
            return max(im.size)
    except Exception:  # noqa: BLE001
        return None


def resolve_engine(wish: str) -> tuple[str, str | None]:
    """``(engine, reason)``: a wish for ``gpu`` becomes ``tiled`` with ``no-mlx`` or ``no-metal`` where the gpu
    engine cannot run; any other wish stays. The check imports mlx, so only the render child calls this."""
    if wish != "gpu":
        return wish, None
    try:
        from summicron.render import _engine_gpu

        why = _engine_gpu.availability()
    except ImportError:
        return "tiled", "no-mlx"
    except Exception:  # noqa: BLE001  (a broken Metal setup must not stop the render)
        return "tiled", "no-metal"
    if why is None:
        return "gpu", None
    return "tiled", "no-mlx" if why == "mlx is not importable" else "no-metal"


def render_job(req: dict, on_line: Callable[[str], None], cancel) -> dict:
    """The real job, run in the child. ``cancel`` only needs ``is_set()``."""
    wish = req.get("engine", "tiled")
    engine, reason = resolve_engine(wish)
    if wish == "gpu":   # the first line of the job: the bridge learns the engine before any progress
        on_line(ENGINE_LINE + engine + (f":{reason}" if reason else ""))

    from summicron.gui import _core
    from summicron.render.api import CancelledError, RenderOptions, render_image

    lines: list[str] = []

    def prog(line) -> None:
        s = str(line)
        if len(lines) < 400:
            lines.append(s)
        on_line(s)

    focus = req.get("focus_xy")
    opts = RenderOptions(
        image_path=Path(req["image_path"]),
        tensor_path=_core.tensor_path(req["lens_id"]),
        focus_xy=(float(focus[0]), float(focus[1])) if focus is not None else None,
        downres=req.get("downres"),
        engine=engine,
        save=False,
        edge_lights="off" if req.get("edge_lights") == "off" else "auto",
    )
    import warnings

    caught: list[str] = []
    try:
        with warnings.catch_warnings(record=True) as rec:
            warnings.simplefilter("always")
            try:
                res = render_image(opts, on_progress=prog, cancel=cancel)
            finally:
                caught = [str(w.message) for w in rec][:50]
    except CancelledError:
        return {"status": "cancelled"}
    caught += [str(w) for w in getattr(res.diagnostics, "warnings", ())][:50]
    arr = res.output_u8
    h, w = int(arr.shape[0]), int(arr.shape[1])
    write_png_atomic(arr, req["out_png"])
    del arr
    src = _source_long_edge(req["image_path"])
    scale = round(max(h, w) / float(src), 4) if src else 1.0
    anchor = None
    for ln in lines:
        m = re.search(r"anchor_m=([0-9.]+)", ln)
        if m:
            anchor = float(m.group(1))
            break
    rs = dict(res.diagnostics.resolved)
    settings = {
        "depth": rs.get("depth_source"),
        "hdr": rs.get("hdr_source"),
        "toneMatched": rs.get("tonemap") == "input-lut",
        "engine": opts.engine,
        "edgeLights": opts.edge_lights != "off",
        # for support and the self-test: what this process was started with
        "mallocLargeCache": "off" if os.environ.get("MallocLargeCache") == "0" else "on",
    }
    return {
        "status": "done", "png_path": req["out_png"], "w": w, "h": h, "scale": scale,
        "meta": {"anchor_m": anchor, "settings": settings},
        "warnings": caught,
    }


def fake_job_for_tests(req: dict, on_line: Callable[[str], None], cancel) -> dict:
    """Stand-in ``job_fn`` for FAST tests (no renderer). ``req["fake"]`` selects the behaviour:
    ``lines`` (list to emit), ``mode`` in ``ok`` | ``coop`` (wait for the token) | ``stall`` (ignore it)
    | ``die`` (SIGKILL self) | ``raise`` (RuntimeError), ``hold_file`` (path touched when running)."""
    import signal

    spec = req.get("fake") or {}
    for ln in spec.get("lines", []):
        on_line(ln)
    hold = spec.get("hold_file")
    if hold:
        Path(hold).write_text("running")
    mode = spec.get("mode", "ok")
    if mode == "die":
        os.kill(os.getpid(), signal.SIGKILL)
    if mode == "raise":
        raise RuntimeError("boom")
    if mode == "stall":
        while True:
            time.sleep(0.05)
    if mode == "coop":
        t_end = time.monotonic() + 60
        while time.monotonic() < t_end:
            if cancel.is_set():
                # leave a partial temp behind to prove cleanup of ".part" files
                Path(f"{req['out_png']}.{os.getpid()}.part").write_bytes(b"x")
                return {"status": "cancelled"}
            time.sleep(0.01)
        raise RuntimeError("coop job never cancelled")
    import numpy as np

    arr = (np.arange(6 * 8 * 3, dtype=np.uint8).reshape(6, 8, 3) * 3) % 251
    write_png_atomic(arr, req["out_png"])
    return {"status": "done", "png_path": req["out_png"], "w": 8, "h": 6, "scale": 1.0,
            "meta": {"anchor_m": None, "settings": {"depth": "lidar", "hdr": "none",
                                                    "toneMatched": False, "engine": req.get("engine")}},
            "pid": os.getpid()}


# --------------------------------------------------------------------------- parent side


class RenderPool:
    """One spawn child at a time. ``run`` blocks; ``cancel`` and ``close`` may come from other threads."""

    def __init__(self, *, recycle_every: int = 10, grace_s: float = 2.0,
                 job_fn: str = DEFAULT_JOB_FN) -> None:
        if recycle_every < 1:
            raise ValueError("recycle_every must be >= 1")
        self._recycle_every = int(recycle_every)
        self._grace_s = float(grace_s)
        self._job_fn = job_fn
        self._ctx = mp.get_context("spawn")
        self._lock = threading.Lock()  # guards the cancel fields and the process handles
        self._reapers: list[threading.Thread] = []
        self._closed = False
        self._running = False
        self._cancel_t: float | None = None
        self._proc = None
        self._conn = None
        self._ev = None
        self._ready = False
        self._done_count = 0
        self._spawn()

    # -- process management

    @property
    def pid(self) -> int | None:
        """PID of the current child (changes on recycle, kill and crash)."""
        return self._proc.pid if self._proc is not None else None

    def _spawn(self) -> None:
        parent, child = self._ctx.Pipe()
        ev = self._ctx.Event()
        proc = self._ctx.Process(target=_child_main, args=(child, ev, self._job_fn), daemon=True)
        with self._lock:
            if self._closed:  # close() landed first: never start a child nobody will stop
                child.close()
                parent.close()
                return
            with _child_env():
                proc.start()
            child.close()
            self._proc, self._conn, self._ev = proc, parent, ev
            self._ready = False
            self._done_count = 0

    @staticmethod
    def _kill(proc) -> None:
        with contextlib.suppress(Exception):
            proc.kill()
        with contextlib.suppress(Exception):
            proc.join(10)

    def _retire(self, proc, conn, *, graceful: bool) -> None:
        """Stop a replaced child off-thread (or at once when it is already dead / not graceful)."""
        if not graceful or not proc.is_alive():
            self._kill(proc)
            with contextlib.suppress(Exception):
                conn.close()
            return
        with contextlib.suppress(Exception):
            conn.send(("exit",))

        def reap() -> None:
            proc.join(10)
            if proc.is_alive():
                self._kill(proc)
            with contextlib.suppress(Exception):
                conn.close()

        t = threading.Thread(target=reap, daemon=True)
        t.start()
        self._reapers = [r for r in self._reapers if r.is_alive()] + [t]

    def _replace(self, *, graceful: bool) -> None:
        proc, conn = self._proc, self._conn
        self._retire(proc, conn, graceful=graceful)
        if not self._closed:
            self._spawn()

    @staticmethod
    def _sweep_temp(out_png: str) -> None:
        for p in Path(out_png).parent.glob(Path(out_png).name + ".*.part"):
            with contextlib.suppress(OSError):
                p.unlink()

    def _wait_ready(self) -> str:
        """Block until the child says ready: ``ready`` | ``stop`` (cancel/close first) | ``dead`` | ``timeout``."""
        t0 = time.monotonic()
        while not self._ready:
            if self._closed or self._cancel_t is not None:
                return "stop"
            try:
                if self._conn.poll(_POLL_S):
                    msg = self._conn.recv()
                    if msg[0] == "ready":
                        self._ready = True
                        break
            except (EOFError, OSError):
                return "dead"
            if not self._proc.is_alive():
                return "dead"
            if time.monotonic() - t0 > _READY_TIMEOUT_S:
                return "timeout"
        # an idle child may have died since it was ready: check the process and the pipe before a job goes out
        try:
            alive = self._proc.is_alive()
            while alive and self._conn.poll(0):
                self._conn.recv()  # stray message from an idle child, or EOF (raises)
        except (EOFError, OSError):
            alive = False
        return "ready" if alive else "dead"

    def _ensure_child(self) -> str:
        """``ok`` | ``stop`` | ``died``. A child that died idle (or a replacement that died before ready)
        is respawned (up to 3 tries); no job was sent, so this is never a ``WorkerDied`` of a job."""
        for _ in range(3):
            st = self._wait_ready()
            if st == "ready":
                return "ok"
            if st == "stop":
                return "stop"
            self._replace(graceful=False)
            if st == "timeout":
                return "died"
            if self._closed:
                return "stop"
        return "died"

    # -- public API

    def run(self, req: dict, on_line: Callable[[str], None]) -> dict:
        out_png = str(req["out_png"])
        with self._lock:
            if self._closed:
                return {"status": "cancelled"}
            self._running = True
            self._cancel_t = None
            self._ev.clear()
        try:
            return self._run(req, on_line, out_png)
        finally:
            with self._lock:
                self._running = False
                self._cancel_t = None

    def _run(self, req: dict, on_line: Callable[[str], None], out_png: str) -> dict:
        st = self._ensure_child()
        if st == "stop":  # cancelled/closed before the job was sent; child kept
            return {"status": "cancelled"}
        if st == "died":
            return {"status": "error", "error": dict(_WORKER_DIED)}
        try:
            self._conn.send(("job", req))
        except (OSError, ValueError):
            self._replace(graceful=False)
            return {"status": "error", "error": dict(_WORKER_DIED)}
        while True:
            ct = self._cancel_t
            if ct is not None and not self._closed and time.monotonic() - ct > self._grace_s:
                # grace is measured from cancel(), not from an idle pipe: a chatty stalled child is killed too
                self._replace(graceful=False)
                self._sweep_temp(out_png)
                return {"status": "cancelled"}
            try:
                got = self._conn.poll(_POLL_S)
                msg = self._conn.recv() if got else None
            except (EOFError, OSError):
                msg = ("eof",)
            if msg is None:
                if self._closed:
                    self._sweep_temp(out_png)
                    return {"status": "cancelled"}
                if not self._proc.is_alive() and not self._conn.poll(0):
                    msg = ("eof",)
                else:
                    continue
            if msg[0] == "line":
                with contextlib.suppress(Exception):
                    on_line(msg[1])
            elif msg[0] == "result":
                self._done_count += 1
                if self._done_count >= self._recycle_every and not self._closed:
                    self._replace(graceful=True)
                if msg[1].get("status") != "done":
                    self._sweep_temp(out_png)
                return msg[1]
            elif msg[0] == "eof":
                self._replace(graceful=False)
                self._sweep_temp(out_png)
                if self._closed:
                    return {"status": "cancelled"}
                return {"status": "error", "error": dict(_WORKER_DIED)}

    def cancel(self) -> None:
        """Set the running job's token; ``run`` kills and respawns the child after ``grace_s``."""
        with self._lock:
            if not self._running or self._cancel_t is not None:
                return
            self._cancel_t = time.monotonic()
            self._ev.set()

    def close(self) -> None:
        """Idempotent. Stops the child, joins every reaper, leaves no zombie."""
        with self._lock:
            if self._closed:
                return
            self._closed = True
            proc, conn = self._proc, self._conn
        if proc is not None:
            with contextlib.suppress(Exception):
                conn.send(("exit",))
            proc.join(2)
            if proc.is_alive():
                self._kill(proc)
            with contextlib.suppress(Exception):
                conn.close()
        for t in list(self._reapers):
            t.join(15)
        self._reapers.clear()

    def __enter__(self) -> RenderPool:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
