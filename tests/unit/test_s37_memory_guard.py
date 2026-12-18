"""s37 B3 (locked-spec-s37-blend.md section 3.3): the memory guard never sees the s37 switches.

* ``_estimate_peak_breakdown`` / ``_memory_guard`` take no switch argument; a render under
  each of the four (back_blend x box_parity) combinations hands the guard byte-identical
  arguments (back call and front call). DOCUMENTATION, not the memory proof: it says the
  estimator is blind to the switches, which is only sound because the K it is given and the
  node count D do not depend on them.
* ``scaled_ksize`` / ``front_scaled`` (the zoomed odd K) are unchanged by ``box_parity`` at
  every long edge for the three box sizes.
* The non-vacuous part: a measured tracemalloc peak of the tent back weights plus the
  ``TentFrontPartition`` (construction and every row read) is not above the legacy peak.
"""
from __future__ import annotations

import inspect
import itertools
import tracemalloc

import numpy as np
import pytest

from summicron.render import _front as fr
from summicron.render import convolve as cv
from tests.fixtures.synthetic_tensor_v2 import FRONT_DIOPTERS
from tests.unit import test_s37_transition as T

COMBOS = list(itertools.product(("legacy", "tent"), ("legacy", "odd")))
LONG_EDGES = (1024, 2048, 2856, 4032, 5712)
BOXES = (183, 243, 251)
SW = ("back_blend", "box_parity")


def test_estimator_and_guard_take_no_switch_argument():
    for fn in (cv._estimate_peak_breakdown, cv._memory_guard, cv._estimate_peak_bytes):
        params = inspect.signature(fn).parameters
        assert not any(k in params for k in SW), fn.__name__


def test_estimate_is_identical_across_the_four_combinations():
    """With D = 11 and the same K the estimate has no input that depends on a switch."""
    kw = dict(kernel_size=45, n_radial=12, front_slabs=13, front_kernel_size=45)
    est = [cv._estimate_peak_breakdown(2048, 1536, 11, **kw) for _ in COMBOS]
    assert all(e == est[0] for e in est)
    back_only = [cv._estimate_peak_breakdown(2048, 1536, 11, kernel_size=45) for _ in COMBOS]
    assert all(e == back_only[0] for e in back_only)
    assert est[0]["total"] > back_only[0]["total"]            # the front call is the larger one


@pytest.mark.slow
def test_render_hands_the_guard_the_same_arguments_for_every_combination(monkeypatch):
    """Spy on the two ``_memory_guard`` calls of a front-bearing render (back, then front)."""
    h, w = 72, 96
    t = T.build_tensor()
    t["corpus_ref_long_edge"] = np.int64(399)                  # round(183 * 96/399) = 44 -> even Z
    ps = w / 399
    assert int(round(183 * ps)) == 44
    rng = np.random.default_rng(5)
    img = rng.uniform(0.2, 0.6, size=(h, w, 3)).astype(np.float32)
    dd = np.linspace(0.6, -0.9, w)[None, :] + np.zeros((h, 1))
    depth = (1.0 / (1.0 / T.FOCUS + dd)).astype(np.float32)
    calls = {}
    real = cv._memory_guard

    def spy(*a, **kw):
        calls[key].append((a, {k: v for k, v in kw.items() if k != "on_progress"}))
        return real(*a, **kw)

    monkeypatch.setattr(cv, "_memory_guard", spy)
    for key in COMBOS:
        calls[key] = []
        bb, bp = key
        cv.render(img, t, depth_m=depth, front_focus=True, front_mask=depth < np.float32(T.FOCUS),
                  back_blend=bb, box_parity=bp)
    base = calls[COMBOS[0]]
    assert len(base) == 2                                       # the back call and the front call
    assert base[0][1]["kernel_size"] == 45 and base[1][1]["front_kernel_size"] == 45
    assert base[1][1]["front_slabs"] == len(FRONT_DIOPTERS) + 1
    for key in COMBOS:
        assert calls[key] == base, key


@pytest.mark.parametrize("long_edge", LONG_EDGES)
@pytest.mark.parametrize("box", BOXES)
def test_zoomed_k_is_unchanged_by_box_parity(long_edge, box):
    """The odd K of the zoom (``scaled_ksize`` / ``front_scaled``) is the same under both
    parities: the kernel build returns a (K, K) kernel of that size either way."""
    ps = long_edge / 5712.0
    k = max(3, int(round(box * ps)) | 1) if ps < 0.95 else box
    r = np.arange(box) - (box - 1) / 2.0
    g = np.exp(-(r[:, None] ** 2 + r[None, :] ** 2) / (2 * (box / 12.0) ** 2)).astype(np.float32)
    bank = np.zeros((1, 2, box, box), np.float32)
    bank[0, 0, box // 2, box // 2] = 1.0
    bank[0, 1] = g / g.sum()
    shapes = {}
    for parity in ("legacy", "odd"):
        out = cv._build_basis_kernel(0, 1, True, np.arange(2, dtype=np.float64), bank,
                                     box, box, ps, k, box_parity=parity)
        shapes[parity] = out.shape
    assert shapes["legacy"] == shapes["odd"] == (k, k) and k % 2 == 1


def _peak(fn):
    fn()                                                        # warm (imports, caches)
    tracemalloc.start()
    try:
        out = fn()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    del out
    return peak


def test_tent_back_weights_and_front_partition_peak_not_above_legacy():
    h, w = 768, 1024
    rng = np.random.default_rng(11)
    zb = rng.uniform(0.6, 25.0, size=(h, w)).astype(np.float32)
    zf = (1.0 / (1.0 / T.FOCUS + rng.uniform(0.0, 1.9, (h, w)))).astype(np.float32)
    front = np.ones((h, w), bool)
    od_f_wf = np.concatenate(([T.FOCUS], T.FRONT_OD))

    def run(back_fn, part_cls):
        def go():
            wb = back_fn(zb, T.V3_OD)
            s = float(wb[3, 0, 0])
            del wb
            part = part_cls(zf, front, od_f_wf)
            for j in range(part.shape[0]):
                s += float(part.row(j)[0, 0])
            return s
        return go

    legacy = _peak(run(cv.compute_slab_weights, fr.FrontPartition))
    tent = _peak(run(cv.compute_slab_weights_tent, fr.TentFrontPartition))
    assert tent <= legacy, (tent, legacy)
