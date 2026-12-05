"""s35 Tier C (C3): gpu memory hygiene over three front renders in one
process (locked-spec-s35-engines.md §3 C3: "memory hygiene (s33 locked-
spec-S33-gpu §2.5) over three front renders in one process, one of them at
the mixed-N size: cache 0 after each gather; active <= entry + 64 MiB; no
growth beyond 64 MiB from render 1 to render 3; the cache limit restored").

The s33 memory rulings apply to the front pass (Q12c). The patterns mirror
the landed s33 hygiene test (tests/unit/test_s33_gpu_core.py:778-791,
unchanged): a sentinel cache limit, and the hygiene measured AFTER each
gather RETURNS — the gather's own ``finally`` restores the caller's limit
and clears the cache once the re-entrant ``_CACHE_LOCK`` depth is back to
0; it is never measured inside a nested call, and ``_LAST_RUN`` / the MLX
peak are never the source (fact 15: both reset per gather; §2.5).

The three renders run in ONE process: a plain front render, a corner-
lights front render, and one at the MIXED-N size (front K 101 -> N 512
with back K 7 -> N 324 in the same render, fact 6): the engine switches
``_config_for(N)`` and the cache limit between those gathers.

Marked ``gpu`` and ``slow``: the test is COLLECTED everywhere and skips at
RUN time where mlx is absent (an in-test ``pytest.importorskip`` — a
module-level skip would collect zero items and exit 5, which the FAST
checklist reads as a failure), and a gpu gate run with
``ISUMMICRON_REQUIRE_GPU=1`` turns a genuinely missing engine into a
FAILURE instead of a skip (the test_s33_gpu_import sentinel pattern).
"""
from __future__ import annotations

import contextlib
import gc
import io
import os

import numpy as np
import pytest

from summicron.render import _tile_schedule as ts
from summicron.render import convolve
from tests.fixtures import front_engine_scenes as fes

pytestmark = [pytest.mark.gpu, pytest.mark.slow]

_REQUIRE_GPU = os.environ.get("ISUMMICRON_REQUIRE_GPU") == "1"
_MIB = 1 << 20
_LIMIT_SENTINEL = 1 << 33


def _need_gpu():
    from summicron.render import _engine_gpu
    reason = _engine_gpu.availability()
    if reason is not None:
        if _REQUIRE_GPU:
            pytest.fail("ISUMMICRON_REQUIRE_GPU=1 but the gpu engine is "
                        f"unavailable: {reason}")
        pytest.skip(f"gpu engine unavailable on this machine: {reason}")


def _render_gpu(scene, lines):
    """One switch-ON front render on gpu (the file's own harness; the
    back gather, both V2b gathers and every front gather route through
    the patched module attribute below)."""
    tensor, u8, depth, mask = scene
    img = u8.astype(np.float32) / 255.0
    with contextlib.redirect_stdout(io.StringIO()):
        _u8o, lin = convolve.render(
            img, tensor, depth_m=depth.astype(np.float32),
            front_focus=True, front_mask=mask, engine="gpu",
            on_progress=lines.append)
    assert any(ln.startswith("  front-pass:") for ln in lines), lines
    assert "not implemented" not in "\n".join(lines), lines
    return lin


def _mixed_n_scene():
    """The mixed-N size on a small frame (C5 method, long edge 2600 ->
    pix_scale 0.4552): front K 101 (N 512), back K 7 (N 324) — ONE render
    with two FFT sides (fact 6), so the engine switches the batch
    configuration and the cache limit between gathers. The condition is
    ASSERTED, never assumed."""
    cr = int(round(96 / (2600.0 / 5712.0)))
    scene = fes.dense_block(dp=0.6, light=15, bright=True, box_f=219,
                            corpus_ref=cr)
    ps = 96.0 / cr
    assert abs(ps - 2600.0 / 5712.0) < 1e-3, ps
    k_f = max(3, int(round(219 * ps)) | 1)
    k_b = max(3, int(round(fes.BOX_B * ps)) | 1)
    assert k_f == 101 and ts.tile_n_for_ksize(k_f) == 512, (ps, k_f)
    assert k_b <= 99 and ts.tile_n_for_ksize(k_b) == 324, (ps, k_b)
    return scene


def test_memory_hygiene_over_three_front_renders(monkeypatch):
    """Three front renders in ONE process (one at the mixed-N size) with
    all four §2.5 hygiene assertions: (a) MLX cache 0 after every gather;
    (b) active memory <= the render's entry + 64 MiB after every gather;
    (c) no growth beyond 64 MiB from render 1 to render 3; (d) the
    caller's cache limit restored (the re-entrant 0.5.2 guard, unchanged).
    """
    # In-test skip: collected everywhere, skipped here where mlx is
    # absent (exit 0, "1 skipped" — not a zero-collection exit 5).
    mx = pytest.importorskip("mlx.core")
    _need_gpu()
    from summicron.render import _engine_gpu

    scenes = [
        ("dense_block", fes.dense_block(dp=0.6, light=15, bright=True)),
        ("corner_lights", fes.corner_light_scene(1.0)),
        ("mixed_n", _mixed_n_scene()),
    ]

    state = {"entry": 0, "gathers": 0}
    real_gather = _engine_gpu.gpu_layered_gather

    def gather_spy(*a, **kw):
        out = real_gather(*a, **kw)
        state["gathers"] += 1
        # (a)+(b), measured only AFTER the gather returned: its finally
        # restored the caller's cache limit and cleared the cache once the
        # re-entrant depth reached 0 again (fact 15).
        cache = int(mx.get_cache_memory())
        assert cache == 0, (
            f"gather {state['gathers']}: MLX cache memory {cache} "
            "left behind after the gather returned")
        active = int(mx.get_active_memory())
        assert active <= state["entry"] + 64 * _MIB, (
            f"gather {state['gathers']}: active memory "
            f"{active / _MIB:.1f} MiB exceeds the render entry "
            f"{state['entry'] / _MIB:.1f} MiB + 64 MiB")
        return out

    # one wrapper serves every gather of the three renders: the back
    # gather and the V2b gathers import the module attribute at render
    # time, and gpu_front_call reaches it as a module global too.
    monkeypatch.setattr(_engine_gpu, "gpu_layered_gather", gather_spy)

    mx.clear_cache()
    limit0 = mx.set_cache_limit(_LIMIT_SENTINEL)
    mx.set_cache_limit(limit0)
    after = []
    for _tag, scene in scenes:
        gc.collect()
        state["entry"] = int(mx.get_active_memory())
        _render_gpu(scene, [])
        after.append(int(mx.get_active_memory()))

    # 1 back gather + 2 V2b gathers + 4 calls per active row per render
    # (fact 1): at least three gathers each.
    assert state["gathers"] >= 3 * len(scenes), state["gathers"]

    # (c) render 1 -> render 3: no growth beyond 64 MiB.
    assert after[2] <= after[0] + 64 * _MIB, (
        f"render 3 active memory {after[2] / _MIB:.1f} MiB exceeds render "
        f"1 {after[0] / _MIB:.1f} MiB + 64 MiB")

    # (d) the caller's cache limit is restored: setting the sentinel back
    # reports the CURRENT value, which must still be the pre-render limit
    # (the s33 pattern, test_s33_gpu_core.py:790).
    assert mx.set_cache_limit(limit0) == limit0
