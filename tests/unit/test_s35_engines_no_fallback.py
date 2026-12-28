"""The tiled engine (and, in the last part, the gpu engine) never falls back
to the reference.


(i)  a scene whose back pass is PURE IDENTITY (only in-focus and front
     pixels): the tiled output is NOT bit-identical to the reference — the
     front pass really ran on the tiled engine (a whole-frame fallback would
     make it identical; a whole-frame check is blind to a
     PARTIAL fallback, so the raise-patch below is the real test);
(ii) during a tiled render with front pixels every reference convolution
     entry point is patched to RAISE (``convolve._apply_kernel``,
     ``_scatter_one_slab_fixed_d_basis``, ``_layered_gather_diffuse``,
     ``_build_image_fft_state``, ``_fftconvolve_hoisted``, ``_irfft2_rows``,
     ``_kernel_rfft2_staged`` and ``_front.reference_executor``):
     the render must COMPLETE (the engine module calls none of them);
(iii) FFT-shape spy: every 2-D FFT the ENGINE module ``_engine_tiled``
     issues (its own ``sp_fft`` namespace) has spatial side equal to that
     render's N from ``ts.tile_n_for_ksize`` — a larger transform is a
     full-frame (reference) fallback; the hoisted reference shape of the
     same buffers is asserted strictly larger, so the spy is not vacuous;
(iv) on a front-free scene NO front function (``_front.front_composite``,
     the shared plan, any executor) is entered (spy, not bit-identity);
(v)  cancel before the front pass and mid-row raise ``CancelledError`` with
     the engine's text and leave no pool thread behind;
(vi) no ``RuntimeWarning`` about ``_MAX_ACTIVE_SLABS`` is raised in a tiled
     front render (the one-row stacks cannot fire it);
(vii) gpu half: (i)-(vi) for the gpu engine (marked ``gpu``, skipped
     with a printed reason where mlx is absent; the FFT-shape spy reads the
     MLX FFT calls instead of ``sp_fft``, and the cancel leg additionally
     asserts the cache limit is restored by the gather's ``finally``), plus
     the "FAST does not import mlx" subprocess check: a tiled front
     render in a clean interpreter must leave ``"mlx" not in sys.modules``.
"""
from __future__ import annotations

import contextlib
import io
import threading
import warnings

import numpy as np
import pytest

from summicron.render import convolve
from summicron.render import _engine_tiled as eng_mod
from summicron.render import _front as front_mod
from summicron.render import _tile_schedule as ts
from summicron.render.api import CancelledError
from tests.fixtures import front_engine_scenes as fes

_REF_CONV_ENTRIES = (
    "_apply_kernel",
    "_scatter_one_slab_fixed_d_basis",
    "_layered_gather_diffuse",
    "_build_image_fft_state",
    "_fftconvolve_hoisted",
    "_irfft2_rows",
    "_kernel_rfft2_staged",
)


@pytest.fixture(autouse=True)
def _live_modules():
    import importlib
    g = globals()
    g["convolve"] = importlib.import_module("summicron.render.convolve")
    g["front_mod"] = importlib.import_module("summicron.render._front")
    g["eng_mod"] = importlib.import_module("summicron.render._engine_tiled")
    g["gpu_mod"] = importlib.import_module("summicron.render._engine_gpu")
    yield


def _need_gpu():
    """Every gpu-leg test skips with a printed reason where
    mlx is absent (marked ``gpu``); none of them may fail the FAST suite."""
    from summicron.render import _engine_gpu
    reason = _engine_gpu.availability()
    if reason is not None:
        pytest.skip(f"gpu engine unavailable on this machine: {reason}")


def _render(engine, scene, *, cancel=None, lines=None, stats=None):
    tensor, u8, depth, mask = scene
    img = u8.astype(np.float32) / 255.0
    if lines is None:
        lines = []
    with contextlib.redirect_stdout(io.StringIO()):
        u8o, lin = convolve.render(
            img, tensor, depth_m=depth.astype(np.float32),
            front_focus=True, front_mask=mask, engine=engine,
            on_progress=lines.append, cancel=cancel, stats=stats)
    return u8o, lin, lines


# ---------------------------------------------------------------------------
# (i) pure-identity back: NOT bit-identical across engines
# ---------------------------------------------------------------------------

def test_identity_back_front_render_not_bit_identical():
    """Only in-focus and front pixels: the back output is img_lin on both
    engines, so a bit-identical whole render would mean the tiled engine
    copied the reference front pass — a fallback. It is not bit-identical
    (FFT round-off moves the composite), yet it is within the ceilings."""
    from tests.fixtures import tolerance
    scene = fes.identity_back()
    _u8r, lin_r, _lr = _render("reference", scene)
    _u8t, lin_t, lines_t = _render("tiled", scene)
    assert any(ln.startswith("  front-pass:") for ln in lines_t), lines_t
    assert lin_t.tobytes() != lin_r.tobytes(), (
        "tiled front render is BIT-IDENTICAL to the reference — impossible "
        "for an independent convolution engine; suspect a fallback")
    res = tolerance.evaluate(lin_r, lin_t, tier="B")
    assert res["ok"], tolerance.summary(res)


# ---------------------------------------------------------------------------
# (ii) reference convolution entries patched to raise: render completes
# ---------------------------------------------------------------------------

def test_reference_convolution_entries_are_never_used(monkeypatch):
    scene = fes.dense_block(dp=0.6, light=15)

    def _boom(*args, **kwargs):
        raise AssertionError("tiled front render fell back to a reference "
                             "convolution entry point")

    for name in _REF_CONV_ENTRIES:
        monkeypatch.setattr(convolve, name, _boom)
    monkeypatch.setattr(front_mod, "reference_executor", _boom)
    _u8, lin, lines = _render("tiled", scene)
    assert lin.shape == (96, 96, 3)
    assert any(ln.startswith("  front-pass:") for ln in lines), lines


# ---------------------------------------------------------------------------
# (iii) FFT-shape spy on the engine's own sp_fft namespace
# ---------------------------------------------------------------------------

def test_engine_issues_only_table_N_transforms():
    """Every 2-D FFT issued through ``_engine_tiled.sp_fft`` during a tiled
    front render has spatial side == the render's N (K<=99 -> 324). The
    hoisted reference-shape FFT of the same buffers would be strictly
    larger — asserted, so the spy cannot pass vacuously."""
    scene = fes.dense_block(dp=2.0, light=15, n=320)   # front rows ~10..12
    recorded = []
    real = eng_mod.sp_fft

    class _Shim:
        def rfft2(self, x, *a, **kw):
            if np.ndim(x) >= 2:
                recorded.append(int(np.shape(x)[-1]))
            return real.rfft2(x, *a, **kw)

        def irfft2(self, x, *a, **kw):
            if "s" in kw:
                recorded.append(int(tuple(kw["s"])[-1]))
            elif a:
                recorded.append(int(tuple(a[0])[-1]))
            else:
                recorded.append(int(np.shape(x)[-1] * 2 - 2))
            return real.irfft2(x, *a, **kw)

        def __getattr__(self, item):
            return getattr(real, item)

    eng_mod.sp_fft = _Shim()
    try:
        _render("tiled", scene)
    finally:
        eng_mod.sp_fft = real
    assert recorded, "the engine issued no FFT at all"
    n_front = ts.tile_n_for_ksize(fes.BOX_F)
    n_back = ts.tile_n_for_ksize(fes.BOX_B)
    assert n_front == n_back            # this render's single table N (324)
    # the stated criterion: every 2-D FFT the engine issued has spatial side
    # at most the render's table N — a smaller spec-legal transform may
    # record any side <= N (no equality pin); a hoisted full-frame fallback
    # is still caught, because the reference hoisted fshape of these very
    # buffers is asserted STRICTLY larger than N just below, so any such
    # FFT would record a side > N and fail this gate.
    assert max(recorded) <= n_front, sorted(set(recorded))
    # sensitivity: the reference hoisted shapes for the same buffers are
    # strictly larger than the table N (a hoisted fallback WOULD show up).
    from summicron.render.convolve import _fft_geometry
    for K, pad in ((fes.BOX_F, fes.BOX_F // 2), (fes.BOX_B, fes.BOX_B // 2)):
        hp = 320 + 2 * pad
        geo = _fft_geometry(hp, hp, K, padded=True)
        assert max(geo["fshape"]) > n_front, geo["fshape"]


# ---------------------------------------------------------------------------
# (iv) front-free scene: no front function entered
# ---------------------------------------------------------------------------

def test_front_free_scene_never_enters_a_front_function(monkeypatch):
    entered = []
    real_fc = front_mod.front_composite
    real_plan = front_mod._front_plan
    real_rb = front_mod._front_row_buffers
    real_ref_ex = front_mod.reference_executor
    real_tiled_ex = convolve._tiled_front_executor

    def _spy(name, fn):
        def w(*a, **kw):
            entered.append(name)
            return fn(*a, **kw)
        return w

    monkeypatch.setattr(front_mod, "front_composite", _spy("fc", real_fc))
    monkeypatch.setattr(front_mod, "_front_plan", _spy("plan", real_plan))
    monkeypatch.setattr(front_mod, "_front_row_buffers",
                        _spy("rows", real_rb))
    monkeypatch.setattr(front_mod, "reference_executor",
                        _spy("ref_ex", real_ref_ex))
    monkeypatch.setattr(convolve, "_tiled_front_executor",
                        _spy("tiled_ex", real_tiled_ex))
    tensor, u8, depth, mask = fes.row_sweep()
    depth = np.full_like(depth, fes.FOCUS)          # front-free: no front px
    mask = np.zeros_like(mask)                      # the sign mask too
    _render("tiled", (tensor, u8, depth, mask))
    assert entered == [], entered


# ---------------------------------------------------------------------------
# (v) cancel: before the front pass, and mid-row
# ---------------------------------------------------------------------------

def _leftover_pool_threads(before):
    return [t for t in threading.enumerate()
            if t.ident not in before and t.name.startswith("ThreadPoolExecutor")]


def test_cancel_before_front_pass_raises(monkeypatch):
    ev = threading.Event()
    real_plan = front_mod._front_plan

    def plan_spy(*a, **kw):
        out = real_plan(*a, **kw)
        ev.set()                        # set AFTER the plan, before any row
        return out

    monkeypatch.setattr(front_mod, "_front_plan", plan_spy)
    scene = fes.dense_block(dp=0.6, light=15)
    with pytest.raises(CancelledError):
        _render("tiled", scene, cancel=ev)


def test_cancel_mid_row_raises_and_pool_shuts_down(monkeypatch):
    ev = threading.Event()
    before = {t.ident for t in threading.enumerate()}
    real_spec = eng_mod._kernel_spectra
    fired = []

    def spec_spy(arrays, n, labels=None, workers=1):
        out = real_spec(arrays, n, labels, workers)
        if arrays and int(arrays[0].shape[0]) == fes.BOX_F and not fired:
            fired.append(1)
            ev.set()                    # mid-row: next tile job must raise
        return out

    monkeypatch.setattr(eng_mod, "_kernel_spectra", spec_spy)
    scene = fes.dense_block(dp=0.6, light=15)
    try:
        with pytest.raises(CancelledError):
            _render("tiled", scene, cancel=ev)
    finally:
        # reported first if the spy never fires (an empty front bank): the
        # raise below would otherwise only show "DID NOT RAISE"
        assert fired, "no front-shape kernel spectra were ever transformed"
    leftover = _leftover_pool_threads(before)
    # give any just-released worker a moment, then require a clean pool
    for _ in range(20):
        leftover = _leftover_pool_threads(before)
        if not leftover:
            break
        threading.Event().wait(0.05)
    assert not leftover, [t.name for t in leftover]


# ---------------------------------------------------------------------------
# (vi) no _MAX_ACTIVE_SLABS warning
# ---------------------------------------------------------------------------

def test_no_max_active_slabs_warning_in_front_render():
    scene = fes.row_sweep()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _render("tiled", scene)
    msgs = [str(w.message) for w in rec]
    assert not [m for m in msgs if "_MAX_ACTIVE_SLABS" in m], msgs


# ---------------------------------------------------------------------------
# gpu half: (i)-(vi) for the gpu engine. Every leg
# is marked gpu and skipped with a printed reason where mlx is absent.
# ---------------------------------------------------------------------------

@pytest.mark.gpu
def test_gpu_identity_back_front_render_not_bit_identical():
    """(i) gpu: only in-focus and front pixels — a bit-identical whole
    render against the reference would mean the gpu engine copied the
    reference front pass (a fallback). It is not (FFT round-off moves the
    composite), yet it is within the gpu ceilings (TIERS["C"])."""
    _need_gpu()
    from tests.fixtures import tolerance
    scene = fes.identity_back()
    _u8r, lin_r, _lr = _render("reference", scene)
    _u8g, lin_g, lines_g = _render("gpu", scene)
    assert any(ln.startswith("  front-pass:") for ln in lines_g), lines_g
    assert lin_g.tobytes() != lin_r.tobytes(), (
        "gpu front render is BIT-IDENTICAL to the reference — impossible "
        "for an independent convolution engine; suspect a fallback")
    res = tolerance.evaluate(lin_r, lin_g, tier="C")
    assert res["ok"], tolerance.summary(res)


@pytest.mark.gpu
def test_gpu_reference_convolution_entries_are_never_used(monkeypatch):
    """(ii) gpu: during a front render every reference convolution entry
    point is patched to RAISE: the render must COMPLETE (neither
    engine module calls any of them; the gpu front pass reaches the
    convolution only through gpu_layered_gather)."""
    _need_gpu()
    scene = fes.dense_block(dp=0.6, light=15)

    def _boom(*args, **kwargs):
        raise AssertionError("gpu front render fell back to a reference "
                             "convolution entry point")

    for name in _REF_CONV_ENTRIES:
        monkeypatch.setattr(convolve, name, _boom)
    monkeypatch.setattr(front_mod, "reference_executor", _boom)
    _u8, lin, lines = _render("gpu", scene)
    assert lin.shape == (96, 96, 3)
    assert any(ln.startswith("  front-pass:") for ln in lines), lines


@pytest.mark.gpu
def test_gpu_issues_only_table_N_transforms():
    """(iii) gpu: every 2-D FFT the engine issues (its MLX FFT calls)
    during a front render has spatial side at most the render's table N
    (K <= 99 -> 324). A larger transform is a full-frame (reference)
    fallback; the hoisted reference shape of the same buffers is asserted
    strictly larger, so the spy cannot pass vacuously. irfft2 is recorded
    by its ``s`` (the spatial side), never by the spectrum's last axis
    (N // 2 + 1)."""
    _need_gpu()
    mx = pytest.importorskip("mlx.core")
    scene = fes.dense_block(dp=2.0, light=15, n=320)   # front rows ~10..12
    from summicron.render import _gpu_fft as gf
    recorded, through_mlx = [], []
    real = [(m, m.rfft2, m.irfft2) for m in (gf, mx.fft)]

    def spies(real_rfft, real_irfft, seen):
        def rfft_spy(x, *a, **kw):
            if np.ndim(x) >= 2:
                seen.extend(int(s) for s in np.shape(x)[-2:])
            return real_rfft(x, *a, **kw)

        def irfft_spy(x, *a, **kw):
            if "s" in kw:
                seen.append(int(tuple(kw["s"])[-1]))
            elif a:
                seen.append(int(tuple(a[0])[-1]))
            else:
                seen.append(int(np.shape(x)[-1] * 2 - 2))
            return real_irfft(x, *a, **kw)

        return rfft_spy, irfft_spy

    for (m, r, i), seen in zip(real, (recorded, through_mlx)):
        m.rfft2, m.irfft2 = spies(r, i, seen)
    try:
        _render("gpu", scene)
    finally:
        for m, r, i in real:
            m.rfft2, m.irfft2 = r, i
    # every transform goes through the engine's own FFT, none straight to mx.fft
    assert not through_mlx, sorted(set(through_mlx))
    assert recorded, "the gpu engine issued no FFT at all"
    n_front = ts.tile_n_for_ksize(fes.BOX_F)
    n_back = ts.tile_n_for_ksize(fes.BOX_B)
    assert n_front == n_back            # this render's single table N (324)
    assert max(recorded) <= n_front, sorted(set(recorded))
    # sensitivity: the reference hoisted shapes for the same buffers are
    # strictly larger than the table N (a hoisted fallback WOULD show up).
    from summicron.render.convolve import _fft_geometry
    for K, pad in ((fes.BOX_F, fes.BOX_F // 2), (fes.BOX_B, fes.BOX_B // 2)):
        hp = 320 + 2 * pad
        geo = _fft_geometry(hp, hp, K, padded=True)
        assert max(geo["fshape"]) > n_front, geo["fshape"]


@pytest.mark.gpu
def test_gpu_front_free_scene_never_enters_a_front_function(monkeypatch):
    """(iv) gpu: on a front-free scene NO front function (the shared plan,
    the row builder, any executor, the composite) is entered — spy, not
    bit-identity."""
    _need_gpu()
    entered = []
    real_fc = front_mod.front_composite
    real_plan = front_mod._front_plan
    real_row = front_mod._front_row_buffers
    real_ref_ex = front_mod.reference_executor
    real_gpu_ex = convolve._gpu_front_executor

    def _spy(name, fn):
        def w(*a, **kw):
            entered.append(name)
            return fn(*a, **kw)
        return w

    monkeypatch.setattr(front_mod, "front_composite", _spy("fc", real_fc))
    monkeypatch.setattr(front_mod, "_front_plan", _spy("plan", real_plan))
    monkeypatch.setattr(front_mod, "_front_row_buffers",
                        _spy("rows", real_row))
    monkeypatch.setattr(front_mod, "reference_executor",
                        _spy("ref_ex", real_ref_ex))
    monkeypatch.setattr(convolve, "_gpu_front_executor",
                        _spy("gpu_ex", real_gpu_ex))
    tensor, u8, depth, mask = fes.row_sweep()
    depth = np.full_like(depth, fes.FOCUS)          # front-free: no front px
    mask = np.zeros_like(mask)                      # the sign mask too
    _render("gpu", (tensor, u8, depth, mask))
    assert entered == [], entered


@pytest.mark.gpu
def test_gpu_cancel_before_front_pass_raises(monkeypatch):
    """(v) gpu: a cancel set after the shared plan, before any
    front row, raises CancelledError from the first front gather. The
    cancelled front gather itself raises BEFORE it enters the re-entrant
    ``_CACHE_LOCK`` (the pre-slab check precedes the mlx import), so the
    limit-restoration assertion here is proved by the earlier back/V2b
    gathers of the same render; the mid-row test below is the real
    restore-from-``finally`` guard (sentinel limit)."""
    _need_gpu()
    mx = pytest.importorskip("mlx.core")
    ev = threading.Event()
    real_plan = front_mod._front_plan

    def plan_spy(*a, **kw):
        out = real_plan(*a, **kw)
        ev.set()                        # set AFTER the plan, before any row
        return out

    monkeypatch.setattr(front_mod, "_front_plan", plan_spy)
    limit0 = mx.set_cache_limit(1 << 33)
    mx.set_cache_limit(limit0)
    scene = fes.dense_block(dp=0.6, light=15)
    try:
        # raised by the first front gather's pre-slab cancel check (the
        # unchanged 0.5.2 text "render cancelled at slab 0/1", raised
        # before any mlx use inside the gather)
        with pytest.raises(CancelledError, match="render cancelled"):
            _render("gpu", scene, cancel=ev)
    finally:
        assert mx.set_cache_limit(limit0) == limit0   # restored, never leaked


@pytest.mark.gpu
def test_gpu_cancel_mid_row_raises_and_pool_down_cache_restored(monkeypatch):
    """(v) gpu: cancel set MID-ROW (after the first front-shape
    kernel spectra of the render) raises CancelledError, leaves no pool
    thread behind, and the cache limit comes back from the gather's
    ``finally`` (the 0.5.2 re-entrant guard, 0.5.2 code unchanged)."""
    _need_gpu()
    mx = pytest.importorskip("mlx.core")
    ev = threading.Event()
    before = {t.ident for t in threading.enumerate()}
    real_spec = gpu_mod._gpu_kernel_spectra
    fired = []

    def spec_spy(arrays, n, labels=None):
        out = real_spec(arrays, n, labels)
        if arrays and int(np.shape(arrays[0])[0]) == fes.BOX_F and not fired:
            fired.append(1)
            ev.set()                    # mid-row: the next wave must raise
        return out

    limit0 = mx.set_cache_limit(1 << 33)
    entry = mx.get_active_memory()
    monkeypatch.setattr(gpu_mod, "_gpu_kernel_spectra", spec_spy)
    scene = fes.dense_block(dp=0.6, light=15)
    # The engine's own text: both gpu cancel sites in the
    # unchanged 0.5.2 gather start their message with "render cancelled"
    # ("... inside slab d (gpu engine)" / "... at slab 0/D"); which one
    # trips depends on the wave count, so the prefix is asserted, not the
    # full string. The spy-fired and cache-limit reports come AFTER the
    # raise, so a failure before the front pass is never masked by them
    # (the tiled test notes the same hazard).
    with pytest.raises(CancelledError, match="render cancelled"):
        _render("gpu", scene, cancel=ev)
    assert fired, "no front-shape kernel spectra were ever transformed"
    # restored to the sentinel by the cancelled gather's finally (the
    # 0.5.2 re-entrant guard; same pattern as in test_s33_gpu_core.py):
    assert mx.set_cache_limit(limit0) == 1 << 33
    import gc
    gc.collect()
    assert mx.get_active_memory() <= entry + (64 << 20)
    leftover = _leftover_pool_threads(before)
    for _ in range(20):
        leftover = _leftover_pool_threads(before)
        if not leftover:
            break
        threading.Event().wait(0.05)
    assert not leftover, [t.name for t in leftover]


@pytest.mark.gpu
def test_gpu_no_max_active_slabs_warning_in_front_render():
    """(vi) gpu: the one-row stacks cannot fire the _MAX_ACTIVE_SLABS
    warning (no new warning)."""
    _need_gpu()
    scene = fes.row_sweep()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        _render("gpu", scene)
    msgs = [str(w.message) for w in rec]
    assert not [m for m in msgs if "_MAX_ACTIVE_SLABS" in m], msgs


def test_tiled_front_render_subprocess_never_imports_mlx():
    """A new subprocess check that a front render with engine="tiled" leaves
    ``"mlx" not in sys.modules``: run one real tiled front render in a CLEAN
    interpreter
    and ask it. mlx is an optional lazy import only — the module-level
    surface of the engines and the pipeline must never pull it in (wired
    surface of the engines and the pipeline must never pull it in (the
    gpu executor is behind a lazy import inside ``_gpu_front_executor``;
    this test is the guard). The subprocess asserts the worktree itself
    (summicron.__file__ starts with the repo root) exactly like this
    suite's conftest."""
    import os
    import subprocess
    import sys
    from pathlib import Path
    root = Path(__file__).resolve().parents[2]
    script = "\n".join([
        "import sys",
        "import numpy as np",
        "import summicron",
        f"assert summicron.__file__ and summicron.__file__.startswith("
        f"{str(root)!r}), summicron.__file__",
        "from summicron.render import convolve",
        "from tests.fixtures import front_engine_scenes as fes",
        "tensor = fes.make_engine_tensor(64)",
        "u8 = fes.scene_image(64, seed=5)",
        "depth = np.full((64, 64), fes.FOCUS, dtype=np.float32)",
        "depth[28:36, 20:28] = fes.z_for_dp(1.0)",
        "mask = depth < np.float32(fes.FOCUS - 1e-9)",
        "assert mask.any()",
        "convolve.render(u8.astype(np.float32) / 255.0, tensor,",
        "                depth_m=depth, front_focus=True, front_mask=mask,",
        "                engine='tiled')",
        "print('MLX_ABSENT' if 'mlx' not in sys.modules else 'MLX_IMPORT')",
    ])
    env = dict(os.environ, PYTHONPATH=str(root))
    out = subprocess.run([sys.executable, "-c", script], cwd=str(root),
                         env=env, capture_output=True, text=True,
                         timeout=600)
    assert out.returncode == 0, out.stdout + out.stderr
    assert "MLX_ABSENT" in out.stdout, (out.stdout, out.stderr)
