"""s35 Tier C package C7b: native front-phase memory, second pass.

Every restructuring of C7b is EXACT: the same float32 operations in the same
order, so the switch-ON output does not change. These tests pin that with
small, fast scenes (no native render, no RSS reading):

* ``front_slab_weights`` (in-place normalisation) against an inline copy of
  the pre-C7b algorithm, and ``front_beyond`` against its ``beyond`` mask;
* ``_radial_basis_weights`` / ``_build_basis_crops`` (one plane at a time)
  against an inline copy of the dense pre-C7b formulation;
* ``front_source_weight_row`` against the rows of ``front_source_weights``;
* the plan: no resident ``omega`` stack, ``omega`` and ``basis_crops`` built
  on first read (one object), and byte-equal to the eager values;
* the engines: the tiled and gpu front calls skip the holes donors and
  return the same arrays as the legacy holes path zeroed outside the region;
* ``render()`` calls ``front_slab_weights`` once (the first Q3 call only
  needs ``beyond``);
* the memory-release helper is a harmless no-op / best effort.
"""
from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest

from summicron.render import _engine_tiled as eng_mod
from summicron.render import _front as front_mod
from summicron.render import convolve
from tests.fixtures import front_engine_scenes as fes

_OD = np.array([0.7, 0.55, 0.43, 0.33, 0.26, 0.2, 0.15, 0.11, 0.09, 0.07,
                0.055, 0.045, 0.04], np.float32)


@pytest.fixture(autouse=True)
def _live_modules():
    import importlib
    g = globals()
    g["convolve"] = importlib.import_module("summicron.render.convolve")
    g["front_mod"] = importlib.import_module("summicron.render._front")
    g["eng_mod"] = importlib.import_module("summicron.render._engine_tiled")
    yield


# --- inline copies of the pre-C7b formulations (the oracle) -----------------

def _old_front_slab_weights(z_t, front, od):
    z_t = np.asarray(z_t, dtype=np.float32)
    front = np.asarray(front, dtype=bool)
    od = np.asarray(od, dtype=np.float32)
    grid = -od
    G = grid.shape[0]
    H, W = z_t.shape
    c = -z_t
    low = front & (c < grid[0])
    if low.any():
        c = np.where(low, grid[0], c).astype(np.float32)
    beyond = front & (c > grid[-1])
    active = front & ~beyond
    w = np.zeros((G, H, W), dtype=np.float32)
    for d in range(G):
        left_foot = grid[d - 1] if d > 0 else grid[0]
        left_peak = grid[d]
        right_peak = grid[d + 1] if d + 1 < G else grid[-1]
        right_foot = grid[d + 2] if d + 2 < G else grid[-1]
        ws = np.zeros((H, W), dtype=np.float32)
        if left_peak > left_foot:
            m = (c >= left_foot) & (c < left_peak)
            t = np.clip((c - left_foot) / (left_peak - left_foot), 0.0,
                        1.0).astype(np.float32)
            ws = np.where(m, t * t * (3.0 - 2.0 * t), ws)
        ws = np.where((c >= left_peak) & (c <= right_peak), np.float32(1.0),
                      ws)
        if right_foot > right_peak:
            m = (c > right_peak) & (c <= right_foot)
            t = np.clip((c - right_peak) / (right_foot - right_peak), 0.0,
                        1.0).astype(np.float32)
            ws = np.where(m, (1.0 - t) * (1.0 - t) * (3.0 - 2.0 * (1.0 - t)),
                          ws)
        w[d] = np.where(active, ws, np.float32(0.0))
    wsum = np.maximum(w.sum(axis=0), 1e-12)
    w = np.where(active[None], w / wsum[None], np.float32(0.0)).astype(
        np.float32)
    return w, beyond


def _old_basis(rf, rc):
    rc = np.asarray(rc, dtype=np.float32)
    Nr = int(rc.shape[0])
    rf = np.asarray(rf, dtype=np.float32)
    H, W = rf.shape
    if Nr == 1:
        return np.ones((1, H, W), dtype=np.float32)
    ri_lo = np.clip(np.searchsorted(rc, rf, side="right") - 1, 0,
                    Nr - 2).astype(np.int32)
    ri_hi = ri_lo + 1
    rc_lo = rc[ri_lo]
    rc_hi = rc[ri_hi]
    span = rc_hi - rc_lo
    span_safe = np.where(span < 1e-12, np.float32(1.0), span)
    t = np.clip((rf - rc_lo) / span_safe, 0.0, 1.0).astype(np.float32)
    basis_w = np.zeros((Nr, H, W), dtype=np.float32)
    yy, xx = np.indices((H, W), dtype=np.int32)
    basis_w[ri_lo, yy, xx] += (1.0 - t).astype(np.float32)
    basis_w[ri_hi, yy, xx] += t
    return basis_w


def _old_crops(rf, rc, wedge_idx, n_ang=8):
    basis_w = _old_basis(rf, rc)
    crops = []
    for ri in range(len(rc)):
        pos = basis_w[ri] > 0
        lst = []
        for a in range(n_ang):
            m = pos & (wedge_idx == a)
            rows = np.flatnonzero(m.any(axis=1))
            if rows.size == 0:
                continue
            cols = np.flatnonzero(m.any(axis=0))
            y0, y1 = int(rows[0]), int(rows[-1]) + 1
            x0, x1 = int(cols[0]), int(cols[-1]) + 1
            lst.append((y0, y1, x0, x1, basis_w[ri, y0:y1, x0:x1].copy()))
        crops.append(lst)
    return crops


def _geometry(H, W):
    cy, cx = (H - 1) / 2.0, (W - 1) / 2.0
    ys = np.arange(H, dtype=np.float32) - np.float32(cy)
    xs = np.arange(W, dtype=np.float32) - np.float32(cx)
    rf = (np.hypot(ys[:, None], xs[None, :])
          / np.float32(np.hypot(cy, cx))).astype(np.float32)
    wedge = ((np.arctan2(ys[:, None], xs[None, :]) + np.pi)
             / (2 * np.pi) * 8).astype(np.int32) % 8
    return rf, wedge


# --- front_slab_weights / front_beyond --------------------------------------

@pytest.mark.parametrize("H,W,seed", [(37, 51, 1), (96, 128, 2)])
def test_front_slab_weights_bytes_equal_to_pre_c7b(H, W, seed):
    rng = np.random.default_rng(seed)
    z = rng.uniform(0.03, 0.7, (H, W)).astype(np.float32)
    front = rng.random((H, W)) < 0.7
    w_old, b_old = _old_front_slab_weights(z, front, _OD)
    w_new, b_new = front_mod.front_slab_weights(z, front, _OD)
    assert w_new.dtype == np.float32 and w_new.shape == w_old.shape
    assert w_new.tobytes() == w_old.tobytes()
    assert b_new.tobytes() == b_old.tobytes()
    assert front_mod.front_beyond(z, front, _OD).tobytes() == b_old.tobytes()


def test_front_beyond_keeps_the_validation():
    z = np.full((8, 8), 0.9, dtype=np.float32)   # farther than the focus
    front = np.ones((8, 8), dtype=bool)
    with pytest.raises(ValueError, match="farther than the focus"):
        front_mod.front_beyond(z, front, _OD)
    with pytest.raises(ValueError, match="strictly decreasing"):
        front_mod.front_beyond(z, front, _OD[::-1].copy())
    with pytest.raises(ValueError, match="front shape"):
        front_mod.front_beyond(z, front[:4], _OD)


# --- radial basis -----------------------------------------------------------

@pytest.mark.parametrize("H,W,nr", [(61, 83, 12), (50, 40, 2), (33, 33, 1),
                                    (120, 90, 5)])
def test_radial_basis_and_crops_bytes_equal_to_dense(H, W, nr):
    rng = np.random.default_rng(7)
    rf, wedge = _geometry(H, W)
    rc = (np.sort(rng.uniform(0.05, 0.95, nr)) if nr > 1
          else np.array([0.5]))
    assert (convolve._radial_basis_weights(rf, rc).tobytes()
            == _old_basis(rf, rc).tobytes())
    new, old = (convolve._build_basis_crops(rf, rc, wedge),
                _old_crops(rf, rc, wedge))
    assert len(new) == len(old)
    for ln, lo in zip(new, old):
        assert len(ln) == len(lo)
        for tn, to in zip(ln, lo):
            assert tn[:4] == to[:4]
            assert tn[4].tobytes() == to[4].tobytes()


# --- omega row / plan -------------------------------------------------------

def test_source_weight_row_equals_stack_rows():
    rng = np.random.default_rng(5)
    H, W = 40, 55
    z = rng.uniform(0.03, 0.7, (H, W)).astype(np.float32)
    front = rng.random((H, W)) < 0.8
    w, _ = front_mod.front_slab_weights(z, front, _OD)
    a = rng.random((H, W)).astype(np.float32) * 1.2 - 0.1   # clipped inside
    om = front_mod.front_source_weights(front, a, w)
    for j in range(w.shape[0]):
        row = front_mod.front_source_weight_row(front, a, w, j)
        assert row.dtype == np.float32
        assert row.tobytes() == om[j].tobytes()


def _plan_for_scene():
    tensor, u8, depth, mask = fes.dense_block(dp=0.6, light=21)
    cap = {}
    real = front_mod._front_plan

    def spy(**kw):
        p = real(**kw)
        cap["plan"] = p
        return p

    front_mod._front_plan = spy
    try:
        img = u8.astype(np.float32) / 255.0
        with contextlib.redirect_stdout(io.StringIO()):
            convolve.render(img, tensor, depth_m=depth.astype(np.float32),
                            front_focus=True, front_mask=mask,
                            bright_thresh=0.5, bright_stamp_gain=2.0)
    finally:
        front_mod._front_plan = real
    return cap["plan"]


def test_plan_holds_no_omega_stack_and_builds_lazily_once():
    p = _plan_for_scene()
    # keys are present, the big values were never materialised by the render
    assert "omega" in p and "basis_crops" in p
    assert dict.__getitem__(p, "omega") is front_mod._LAZY_MISSING
    # (the reference executor reads basis_crops once, so it is cached)
    om = p["omega"]
    assert om.shape[0] == p["F"] + 1
    assert p["omega"] is om                      # one object for every reader
    for j in range(om.shape[0]):
        assert p["omega_row"](j).tobytes() == om[j].tobytes()
    # the active rows are the full-frame omega skip rows
    expect = [j for j in range(om.shape[0])
              if not (float(om[j].max()) < convolve._EMPTY_SKIP_THRESH)]
    assert list(p["rows"]) == expect


def test_row_buffers_rows_come_from_the_row_helper():
    p = _plan_for_scene()
    j = list(p["rows"])[-1]
    row = front_mod._front_row_buffers(p, j)
    om = p["omega"]
    pf = p["front_pad"]
    want = np.pad(om[j], ((pf, pf), (pf, pf)), mode="reflect")
    assert row["om_pad"].tobytes() == want.tobytes()
    # a hand-built plan that only carries a full omega still works
    legacy = dict(p)
    legacy.pop("omega_row")
    row2 = front_mod._front_row_buffers(legacy, j)
    assert row2["om_pad"].tobytes() == want.tobytes()


def test_row_colour_buffers_equal_the_pre_c7b_expressions():
    p = _plan_for_scene()
    j = list(p["rows"])[0]
    row = front_mod._front_row_buffers(p, j)
    ip, bm = p["img_padded"], p["bright_mask"]
    om3 = row["om_pad"][..., None]
    assert row["col_full"].tobytes() == (ip * om3).tobytes()
    assert row["col_diff"].tobytes() == ((ip - ip * bm) * om3).tobytes()
    assert row["col_bright"].tobytes() == ((ip * bm) * om3).tobytes()
    cf, cd, cb = front_mod._v2c_colour_arrays(p)
    pf = p["front_pad"]
    up3 = np.pad(p["u"], ((pf, pf), (pf, pf)), mode="reflect")[:, :, None]
    ib = ip * bm
    assert cf.tobytes() == (ip * up3).astype(np.float32).tobytes()
    assert cd.tobytes() == ((ip - ib) * up3).astype(np.float32).tobytes()
    assert cb.tobytes() == (ib * up3).astype(np.float32).tobytes()


# --- render level -----------------------------------------------------------

def _render(engine, scene, **kw):
    tensor, u8, depth, mask = scene
    img = u8.astype(np.float32) / 255.0
    kw.setdefault("bright_thresh", 0.5)
    kw.setdefault("bright_stamp_gain", 2.0)
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin = convolve.render(
            img, tensor, depth_m=depth.astype(np.float32),
            front_focus=True, front_mask=mask, engine=engine, **kw)
    return lin


def test_render_builds_the_partition_once_and_never_the_stack():
    """Native memory (RULINGS 2026-12-02): render() builds ONE row-lazy
    FrontPartition and never the (F+1, H, W) stack through front_slab_weights."""
    real_cls = front_mod.FrontPartition
    real_fn = front_mod.front_slab_weights
    built, stacks = [], []

    class Spy(real_cls):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            built.append(self.shape)

    def spy(*a, **k):
        out = real_fn(*a, **k)
        stacks.append(out[0].shape)
        return out

    front_mod.FrontPartition = Spy
    front_mod.front_slab_weights = spy
    try:
        _render("reference", fes.dense_block(dp=0.6, light=21))
    finally:
        front_mod.FrontPartition = real_cls
        front_mod.front_slab_weights = real_fn
    assert len(built) == 1, built
    assert stacks == [], stacks


def test_tiled_front_call_skips_holes_and_equals_the_legacy_path():
    scene = fes.dense_block(dp=0.6, light=21)
    new = _render("tiled", scene)
    real = eng_mod.tiled_layered_gather
    flags = []

    def legacy(**kw):
        flags.append(kw.pop("_skip_holes", False))
        return real(**kw)           # the holes path runs, as before C7b

    eng_mod.tiled_layered_gather = legacy
    try:
        old = _render("tiled", scene)
    finally:
        eng_mod.tiled_layered_gather = real
    assert any(flags), "the front calls must request the holes skip"
    assert new.tobytes() == old.tobytes()


def test_release_freed_memory_is_a_harmless_best_effort():
    front_mod._release_freed_memory()
    front_mod._release_freed_memory()       # repeatable, never raises


# --- reference V2b donor skip -----------------------------------------------

class _NoSkip:
    """Stand-in for the ContextVar that never enables the donor skip."""

    def __init__(self):
        self.requested = 0

    def get(self):
        return False

    def set(self, value):
        self.requested += int(bool(value))
        return object()

    def reset(self, token):
        pass


def test_holes_possible_equals_the_tiled_prediction():
    from summicron.render import _tile_schedule as ts

    rng = np.random.default_rng(9)
    for H, W, D in [(20, 30, 4), (16, 16, 1), (12, 40, 11)]:
        w = rng.random((D, H, W)).astype(np.float32)
        w /= w.sum(axis=0, keepdims=True)
        assert (convolve._holes_possible(w)
                == ts.predict_holes(w, convolve._EMPTY_SKIP_THRESH)) is True
        w2 = w.copy()
        w2[:, 3, 4] = 0.0                      # a pixel no slab covers
        assert convolve._holes_possible(w2) is True
        assert (convolve._holes_possible(w2)
                == ts.predict_holes(w2, convolve._EMPTY_SKIP_THRESH))
        assert not convolve._holes_possible(w)


def test_reference_v2b_donor_skip_does_not_change_the_render():
    scene = fes.dense_block(dp=0.6, light=21)
    skipped = _render("reference", scene)
    stub = _NoSkip()
    real = convolve._SKIP_IDLE_DONORS
    convolve._SKIP_IDLE_DONORS = stub
    try:
        legacy = _render("reference", scene)
    finally:
        convolve._SKIP_IDLE_DONORS = real
    assert stub.requested >= 2, "V2b must request the skip for both gathers"
    assert skipped.tobytes() == legacy.tobytes()


def test_reference_v2c_spectra_cache_cap_does_not_change_the_render():
    """Above the cap the hoisted V2c spectra are built per call and dropped;
    at or below it they are cached across rows. Same bytes either way."""
    scene = fes.dense_block(dp=0.6, light=21)
    cached = _render("reference", scene)
    builds = []
    real_build = convolve._build_image_fft_state

    def spy(*a, **k):
        builds.append(1)
        return real_build(*a, **k)

    convolve._build_image_fft_state = spy
    old_cap = front_mod._V2C_SPECTRA_CACHE_BYTES
    front_mod._V2C_SPECTRA_CACHE_BYTES = 0
    try:
        uncached = _render("reference", scene)
    finally:
        front_mod._V2C_SPECTRA_CACHE_BYTES = old_cap
        convolve._build_image_fft_state = real_build
    assert cached.tobytes() == uncached.tobytes()
    assert len(builds) > 0
