"""s40 T2 adversarial: ``back_halo`` on the tiled / gpu engines (locked-spec-r9.md items 5, 9, 10;
A1, A2.2). Probes and logs: ``runs/s40/adv-t2/``.

FAST rows use ``s37.tiny_v3_tensor`` scenes; the gpu rows carry the ``gpu`` marker and run in
``isummicron-gpu`` (skip elsewhere unless ``ISUMMICRON_REQUIRE_GPU=1``).
"""
from __future__ import annotations

import contextlib
import io
import os
import warnings
from unittest import mock

import numpy as np
import pytest

from summicron.render import _engine_tiled as et
from summicron.render import _halo
from summicron.render import _tile_schedule as ts
from summicron.render import convolve as cv
from tests.fixtures import halo_truth as ht
from tests.fixtures import s37_truth as s37
from tests.fixtures import tolerance as tol

_REQUIRE_GPU = os.environ.get("ISUMMICRON_REQUIRE_GPU") == "1"


def _need_gpu():
    from summicron.render import _engine_gpu
    reason = _engine_gpu.availability()
    if reason is not None:
        if _REQUIRE_GPU:
            pytest.fail(f"ISUMMICRON_REQUIRE_GPU=1 but gpu unavailable: {reason}")
        pytest.skip(f"gpu unavailable: {reason}")


def _render(img, depth, *, halo, engine, notes=None, **extra):
    T = s37.tiny_v3_tensor()
    kw = dict(depth_m=depth, back_blend="tent", box_parity="odd", hdr_source="macos",
              front_focus=True, front_mask=np.zeros(depth.shape, bool), back_halo=halo,
              engine=engine, on_progress=(notes.append if notes is not None else None))
    kw.update(extra)
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, lin = cv.render(img, T, **kw)
    return np.asarray(lin)


def _lights_cliff(val=100.0, invert=False):
    img, depth = ht.tiny_cliff()
    img = img.copy()
    if invert:   # wrong polarity: bright arm FAR, dim wall NEAR(er)
        depth = depth[:, ::-1].copy()
        img = np.where(np.arange(img.shape[1])[None, :, None] < img.shape[1] // 2,
                       np.float32(0.9), np.float32(0.05)).astype(np.float32) * np.ones_like(img)
    h, w = depth.shape
    img[h // 2 - 1:h // 2 + 1, w // 2 - 2:w // 2 + 1] = val
    return img, depth


# ---------------------------------------------------------------------------
# Tile seams: the per-tile identity fast path never skips a tile that the mask touches
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("hole_dx", [-1, 0, 1])
def test_tiled_fast_path_never_skips_a_touched_tile(hole_dx):
    """A far wall with ONE near pixel placed at the reach boundary of the neighbouring tile's
    weighted pixels (and one pixel either side). Every tile whose read reach over its weighted
    pixels sees M != 1 must take the masked job (brute force over the union of K x K windows)."""
    from tests.unit.test_s33_tiled_core import _gather_kwargs, _tensor
    t = _tensor("35")
    od = np.asarray(t["object_distances_m"])
    h, w, K, tn = 160, 200, 67, 100
    depth = np.full((h, w), float(od[-1]), np.float32)
    kw = _gather_kwargs(np.full((h, w, 3), 0.3, np.float32), depth, K=K)
    kw["fft_state"] = None
    T, tiles = ts.plan_tiles(h, w, K, tn)
    # the first tile ends at T; its last output column reads padded cols up to T - 1 + K - 1,
    # i.e. image col T - 1 + K - 1 - pad. Put the near pixel there (+ hole_dx).
    pad = K // 2
    x = min(w - 1, T - 1 + K - 1 - pad + hole_dx)
    depth[h // 2, x] = 0.701          # just behind focus: dsrc ~ 0 -> M = 0 for every d >= 1
    kw["depth_m"] = depth
    kw["slab_w"] = cv.compute_slab_weights_tent(depth, od)
    seen = []
    orig = et._tile_job_halo

    def spy(ctx, tile, *a, **k):
        seen.append((ctx.d, tuple(tile)))
        return orig(ctx, tile, *a, **k)
    with mock.patch.object(et, "_tile_job_halo", spy), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        et.tiled_layered_gather(src_mask=od, _tile_n=tn, **kw)
    dsrc_pad = np.pad(1.0 / od[0] - 1.0 / depth.astype(np.float64), pad, mode="reflect").astype(np.float32)
    Dn = _halo.slab_depths_diopters(od)
    missed = []
    for d in range(1, len(od)):
        sw = kw["slab_w"][d]
        if float(sw.max()) < cv._EMPTY_SKIP_THRESH:
            continue
        M = _halo.mask_weights(dsrc_pad, Dn[d])
        for tile in tiles:
            y0, y1, x0, x1 = tile
            sup = sw[y0:y1, x0:x1] != 0
            if not sup.any():
                continue
            touched = False
            for yy, xx in zip(*np.nonzero(sup)):
                win = M[y0 + yy:y0 + yy + K, x0 + xx:x0 + xx + K]
                if win.min() < 1.0 and win.max() > 0.0:
                    touched = True
                    break
            if touched and (d, tuple(tile)) not in seen:
                missed.append((d, tile))
    assert not missed, f"tiles that read a non-trivial mask ran today's job: {missed[:5]}"


# ---------------------------------------------------------------------------
# Semantics: occlusion compositing (A1), fold mode (A2.2), the memory guard
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("engine", ["tiled"])
def test_occlusion_on_auto_is_silently_off_bytes_and_notes(engine):
    """A1: occlusion on hands off to the reference engine; ``auto`` must be off, byte-identical to
    an explicit off render, with no back_halo note at all."""
    from summicron.render._resolve import BACK_HALO_NOTE_GUARD, BACK_HALO_NOTE_ON
    img, depth = ht.tiny_cliff()
    n_off, n_auto = [], []
    off = _render(img, depth, halo="off", engine=engine, occlusion_compositing="on", notes=n_off)
    auto = _render(img, depth, halo="auto", engine=engine, occlusion_compositing="on", notes=n_auto)
    assert auto.tobytes() == off.tobytes()
    assert BACK_HALO_NOTE_GUARD not in n_auto and BACK_HALO_NOTE_ON not in n_auto
    with pytest.raises(ValueError):
        _render(img, depth, halo="on", engine=engine, occlusion_compositing="on")


@pytest.mark.parametrize("engine", ["tiled"])
@pytest.mark.parametrize("fold", ["flag_off", "no_mask"])
def test_fold_mode_auto_off_and_on_refused(engine, fold):
    """A2.2 on tiled: folded mapping -> auto == off bytes, explicit on raises ValueError."""
    img, depth = ht.tiny_cliff()
    extra = {"front_focus": False} if fold == "flag_off" else {"front_mask": None}
    off = _render(img, depth, halo="off", engine=engine, **extra)
    auto = _render(img, depth, halo="auto", engine=engine, **extra)
    assert auto.tobytes() == off.tobytes()
    with pytest.raises(ValueError):
        _render(img, depth, halo="on", engine=engine, **extra)


def test_tiled_auto_guard_binding_on_the_front_phase(monkeypatch):
    """Budget between the halo-off and halo-on FRONT-phase estimates (the second guard call binds,
    the back-only call admits): auto must render off, bytes equal, one guard note."""
    from summicron.render._resolve import BACK_HALO_NOTE_GUARD
    from summicron.render import _halo as halo_rule
    # s41 R-HO: the tiny tensor (128 px reference) is far above the blur-strength limit; lift it so
    # "auto" reaches the memory guard, which is what this test is about.
    monkeypatch.setattr(halo_rule, "AUTO_MAX_SLOPE", float("inf"))
    img, depth = ht.tiny_cliff()
    fm = np.zeros(depth.shape, bool)
    fm[:6, :6] = True
    depth = depth.copy()
    depth[fm] = 0.5
    calls = []
    og = cv._memory_guard

    def spy(h, w, d, **k):
        calls.append((h, w, d, dict(k)))
        return og(h, w, d, **k)
    monkeypatch.setattr(cv, "_memory_guard", spy)
    off = _render(img, depth, halo="off", engine="tiled", front_mask=fm)
    fronts = [c for c in calls if c[3].get("front_slabs")]
    assert fronts, "no front-phase guard call: the scene has no front pixels"
    h, w, d, k = fronts[0]
    k = {x: y for x, y in k.items() if x not in ("on_progress", "back_halo", "engine")}
    e_off = cv._estimate_peak_bytes(h, w, d, engine="tiled", **k)
    e_on = cv._estimate_peak_bytes(h, w, d, engine="tiled", back_halo=True, **k)
    kb = {x: y for x, y in k.items() if x not in ("front_slabs", "front_kernel_size")}
    e_back_on = cv._estimate_peak_bytes(h, w, d, engine="tiled", back_halo=True, **kb)
    assert e_on > e_off
    budget = (e_off + e_on) // 2
    monkeypatch.setattr(cv, "_memory_guard", og)
    monkeypatch.setattr(cv, "_budget_bytes", lambda: budget)
    notes = []
    auto = _render(img, depth, halo="auto", engine="tiled", front_mask=fm, notes=notes)
    if e_back_on <= budget:   # only meaningful when the back-only guard would have admitted
        assert notes.count(BACK_HALO_NOTE_GUARD) == 1
    assert auto.tobytes() == off.tobytes()


# ---------------------------------------------------------------------------
# Bright channel (not renormalised) at stamp gains 2 / 4 / 8, and a wrong-polarity scene
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("gain", [2.0, 4.0, 8.0])
@pytest.mark.parametrize("invert", [False, True], ids=["near-arm", "wrong-polarity"])
def test_tiled_bright_stamp_gain_tier_b(gain, invert):
    img, depth = _lights_cliff(8.0, invert=invert)
    ref = _render(img, depth, halo="on", engine="reference", bright_stamp_gain=gain, bright_thresh=1.0)
    til = _render(img, depth, halo="on", engine="tiled", bright_stamp_gain=gain, bright_thresh=1.0)
    res = tol.evaluate(ref.astype(np.float32), til.astype(np.float32), "B")
    if gain >= 8.0:
        # s33 stress family (L1 gain >= 8): Tier B p99.9 vs the reference fails for halo OFF too
        # (1.12e-6 on this scene). Proxy for the vs-truth ratio: halo-on p99.9 <= 1.5 x halo-off p99.9.
        r0 = _render(img, depth, halo="off", engine="reference", bright_stamp_gain=gain, bright_thresh=1.0)
        t0 = _render(img, depth, halo="off", engine="tiled", bright_stamp_gain=gain, bright_thresh=1.0)
        res0 = tol.evaluate(r0.astype(np.float32), t0.astype(np.float32), "B")
        for reg in ("full", "edge"):
            assert res[reg]["finite"][2] and res[reg]["u8"][2] and res[reg]["energy"][2], tol.summary(res)
            assert res[reg]["p999_e"][0] <= 1.5 * max(res0[reg]["p999_e"][0], 1e-9), (
                tol.summary(res), tol.summary(res0))
    else:
        assert res["ok"], tol.summary(res)


def test_all_zero_mask_scene_is_finite_and_equals_unmasked_back():
    """Every source nearer than every slab's cut (all at a tiny back offset): M == 0 for d >= 1,
    coverage 0 everywhere -> no NaN/Inf, and the gather equals the unmasked one."""
    from tests.unit.test_s33_tiled_core import _gather_kwargs, _tensor
    t = _tensor("35")
    od = np.asarray(t["object_distances_m"])
    h, w = 90, 120
    rng = np.random.default_rng(3)
    depth = np.full((h, w), 0.7005, np.float32)     # every source at a tiny back offset: M == 0, d >= 1
    kw = _gather_kwargs(rng.uniform(0, 2, (h, w, 3)).astype(np.float32), depth, K=67)
    kw["slab_w"] = cv.compute_slab_weights_tent(depth, od)
    assert float(kw["slab_w"][1:].max()) > 0.0, "vacuous: no slab d >= 1 carries weight"
    kw["fft_state"] = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        a = et.tiled_layered_gather(src_mask=od, **kw)
        b = et.tiled_layered_gather(**kw)
    for x, y in zip(a, b):
        assert np.isfinite(np.asarray(x)).all()
        assert np.array_equal(np.asarray(x), np.asarray(y)), "all-zero mask must equal the unmasked gather"


# ---------------------------------------------------------------------------
# GPU: determinism, occlusion / fold semantics
# ---------------------------------------------------------------------------

@pytest.mark.gpu
def test_gpu_halo_on_deterministic_same_batch_config():
    _need_gpu()
    img, depth = _lights_cliff(100.0)
    a = _render(img, depth, halo="on", engine="gpu")
    b = _render(img, depth, halo="on", engine="gpu")
    assert a.tobytes() == b.tobytes()


@pytest.mark.gpu
def test_gpu_occlusion_and_fold_semantics():
    _need_gpu()
    img, depth = ht.tiny_cliff()
    off = _render(img, depth, halo="off", engine="gpu", occlusion_compositing="on")
    auto = _render(img, depth, halo="auto", engine="gpu", occlusion_compositing="on")
    assert auto.tobytes() == off.tobytes()
    off = _render(img, depth, halo="off", engine="gpu", front_focus=False)
    auto = _render(img, depth, halo="auto", engine="gpu", front_focus=False)
    assert auto.tobytes() == off.tobytes()
    with pytest.raises(ValueError):
        _render(img, depth, halo="on", engine="gpu", front_focus=False)
