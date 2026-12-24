"""Child-side job functions for the s36 Phase W adversarial tests (imported by the spawned worker).

Stdlib only at module level: the spawned child imports this module through ``RenderPool(job_fn=...)``.
"""
from __future__ import annotations

import time


def chatty_stall(req, on_line, cancel):
    """Ignores the token and keeps printing a progress line every 10 ms (faster than the pool's 50 ms poll)."""
    while True:
        on_line("  Slab 1/3")
        time.sleep(0.01)


def quick_ok(req, on_line, cancel):
    """Delegates to the shipped fake (writes a tiny PNG, returns done)."""
    from summicron.gui.worker import fake_job_for_tests

    return fake_job_for_tests(req, on_line, cancel)


def ssim_warning(req, on_line, cancel):
    """A done job that carries the renderer's 'Center SSIM' warning, as ``worker.render_job`` returns it."""
    return {**quick_ok(req, on_line, cancel), "warnings": ["Center SSIM 0.670 < 0.80"]}


def slow_coop(req, on_line, cancel):
    """Runs about 1 s, polling the token every 10 ms (a cooperative renderer), then succeeds like the fake."""
    t_end = time.monotonic() + 1.0
    while time.monotonic() < t_end:
        if cancel.is_set():
            return {"status": "cancelled"}
        on_line("  Slab 1/3") if int(time.monotonic() * 10) % 5 == 0 else None
        time.sleep(0.01)
    return quick_ok(req, on_line, cancel)
