"""0.6.1: small leftovers beside a claimed strip join it (``_layers._join_leftovers``)."""
from __future__ import annotations

import numpy as np
import pytest
from scipy import ndimage as ndi

from summicron.render import _layers

F4 = np.float32
Q = -.125               # the front cut
LO, HI = -.2, .157      # near side and far wall of the direct scenes: the step is 0.357 D


def _sleeve(seed, width=400, slide=8):
    """A rounded near surface before a far wall, its depth sliding past the cut towards
    its edge. Returns ``(D, image, d)``; ``d`` > 0 inside the surface (the photo edge)."""
    y, x = np.mgrid[:240, :width]
    r = np.random.default_rng(seed)
    d = 130 + .05 * (x % 400) + 4 * np.sin(x / 60 + seed) - y
    run = slide + 3 * np.sin(x / 25 + seed)
    D = np.where(d > 0, -.18 + .2 * np.clip(1 - d / np.maximum(run, .1), 0, 1), .85)
    D = ndi.gaussian_filter(D, .8) + .004 * r.standard_normal(D.shape)
    bg = np.where((x // 35) % 2, .02, .12)[..., None] * np.array([1, .9, .7])
    im = np.where((d > 0)[..., None], np.array([.42, .27, .19]), bg)
    im = ndi.gaussian_filter(im, (.6, .6, 0)) * (1 + .01 * r.standard_normal((*D.shape, 1)))
    return D.astype(F4), im.astype(F4), d


def _background_on_subject(D, im, d):
    """Subject pixels that show background after ``peel`` and compositing."""
    (P, a, _, _), (_, bg, _) = _layers.peel(D, im, np.zeros(D.shape, F4), Q, 1.0, 0, {}, _layers.CPU,
                                            np.zeros(D.shape, bool))
    comp = P + (1 - a[..., None]) * bg
    err = np.abs(np.sqrt(np.clip(comp, 0, 1)) - np.sqrt(im)).max(-1)
    return int(((d > 1.5) & (err > .1)).sum())


def test_no_subject_pixel_shows_background_at_a_sliding_edge(monkeypatch):
    scenes = [_sleeve(s) for s in range(12)]
    fixed = sum(_background_on_subject(*s) for s in scenes)
    monkeypatch.setattr(_layers, "_join_leftovers", lambda D, n, claimed, q, light=None: claimed)
    today = sum(_background_on_subject(*s) for s in scenes)
    assert today > 0 and fixed == 0, (today, fixed)


def _direct():
    """``(D, near, claimed)``: near side left of column 50, claim on columns 50-51, far wall."""
    D = np.full((64, 96), HI, F4)
    near = np.zeros(D.shape, bool)
    near[:, :50] = True
    D[near] = LO
    claimed = np.zeros(D.shape, bool)
    claimed[:, 50:52] = True
    D[claimed] = LO
    return D, near, claimed


def _group(D, rows, cols, score):
    D[rows, cols] = LO + score * (HI - LO)
    out = np.zeros(D.shape, bool)
    out[rows, cols] = True
    return out


def test_a_group_of_the_near_sides_depth_joins():
    D, near, claimed = _direct()
    g = _group(D, slice(20, 24), slice(53, 55), .28)
    np.testing.assert_array_equal(_layers._join_leftovers(D, near, claimed, Q), claimed | g)


def test_a_group_far_up_the_ramp_does_not_join():
    D, near, claimed = _direct()
    _group(D, slice(20, 24), slice(53, 55), .7)
    assert D[20, 53] < Q + _layers.CUT_STEP_D           # it is a candidate; only its depth keeps it out
    np.testing.assert_array_equal(_layers._join_leftovers(D, near, claimed, Q), claimed)


def test_a_deep_group_and_a_light_do_not_join():
    D, near, claimed = _direct()
    _group(D, slice(20, 24), slice(53, 62), .28)        # its end is 10 px from the claim
    np.testing.assert_array_equal(_layers._join_leftovers(D, near, claimed, Q), claimed)
    D, near, claimed = _direct()
    light = _group(D, slice(20, 24), slice(53, 55), .28)
    np.testing.assert_array_equal(_layers._join_leftovers(D, near, claimed, Q, light), claimed)


def test_an_empty_claim_stays_empty():
    D, near, claimed = _direct()
    _group(D, slice(20, 24), slice(53, 55), .28)
    empty = np.zeros_like(claimed)
    np.testing.assert_array_equal(_layers._join_leftovers(D, near, empty, Q), empty)


def test_a_chain_of_groups_joins_to_its_end():
    D, near, claimed = _direct()
    claimed[10:] = False
    D[10:, 50:52] = HI
    chain = np.zeros_like(claimed)
    for y in (11, 14, 17, 20, 23, 26):
        chain |= _group(D, slice(y, y + 1), slice(53, 54), .28)
    np.testing.assert_array_equal(_layers._join_leftovers(D, near, claimed, Q), claimed | chain)


def _claim_inputs():
    """2048 px long, so ``claim_strip`` at frac 1 is the detection size."""
    D, im, _ = _sleeve(3, width=_layers.CUT_LONG_EDGE)
    return D, D < Q, im


@pytest.mark.parametrize("k", [2, 3])
def test_the_joined_area_is_the_same_at_larger_sizes(k):
    D, n, im = _claim_inputs()
    small = _layers.claim_strip(D, n, im, 1.0, q=Q)
    assert (small & ~_layers.claim_strip(D, n, im, 1.0)).sum() > 0      # the rule acts here
    big = [np.repeat(np.repeat(x, k, 0), k, 1) for x in (D, n, im, small)]
    got = _layers.claim_strip(*big[:3], float(k), q=Q)
    assert not (got & big[1]).any()
    assert (got ^ big[3]).sum() <= 0.1 * big[3].sum()


def test_without_a_cut_the_claim_is_todays(monkeypatch):
    D, n, im = _claim_inputs()
    joined = _layers.claim_strip(D, n, im, 1.0, q=Q)

    def boom(*args, **kwargs):
        raise AssertionError("the leftovers rule ran without a cut")

    monkeypatch.setattr(_layers, "_join_leftovers", boom)
    plain = _layers.claim_strip(D, n, im, 1.0)
    assert plain.any() and not (plain & ~joined).any() and (joined & ~plain).any()
