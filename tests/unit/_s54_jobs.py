"""Job functions for the GUI engine tests: they run in a real spawned render child, without the renderer."""
import os
import signal

from summicron.gui import worker


def _ok(req, on_line):
    on_line("Loading image: demo.heic")
    res = worker.fake_job_for_tests({**req, "fake": {}}, on_line, None)
    res["meta"]["settings"]["engine"] = req["engine"]
    return res


def _die_on_gpu(req, on_line, *, say_first: bool):
    if req["engine"] != "gpu":
        return _ok(req, on_line)
    if say_first:
        on_line(worker.ENGINE_LINE + "gpu")
        on_line("Loading image: demo.heic")
    os.kill(os.getpid(), signal.SIGKILL)


def dies_in_the_render(req, on_line, cancel):
    return _die_on_gpu(req, on_line, say_first=True)


def dies_before_the_engine_line(req, on_line, cancel):
    return _die_on_gpu(req, on_line, say_first=False)


def fails_after_a_gpu_render(req, on_line, cancel):
    """The real render job; on the gpu it raises after the picture is done, so the same child, which has just
    used mlx, renders the CPU try."""
    res = worker.render_job(req, on_line, cancel)
    if req["engine"] == "gpu":
        raise RuntimeError("after the gpu render")
    return res


def resolves(req, on_line, cancel):
    """The child's own engine check, then the engine it chose."""
    engine, reason = worker.resolve_engine(req["engine"])
    if req["engine"] == "gpu":
        on_line(worker.ENGINE_LINE + engine + (f":{reason}" if reason else ""))
    return _ok({**req, "engine": engine}, on_line)
