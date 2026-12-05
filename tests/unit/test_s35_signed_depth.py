"""s35 A4: signed depth leaf functions (diopter and linear)."""
from __future__ import annotations

import numpy as np
import pytest

from summicron.depth.diopter import diopter_equivalent_depth, signed_equivalent_depth
from summicron.depth.estimate import apply_tap_focus_shift, signed_tap_focus_shift
from tests.fixtures.signed_depth import FRONT_DP, Z_FAR, Z_FOCUS, mixed_depth

ANCHOR = 2.0


def _signed(depth, gain=1.0, anchor=ANCHOR):
    return signed_equivalent_depth(
        depth, anchor, gain=gain, z_focus=Z_FOCUS, z_far=Z_FAR, front_nodes_dp=FRONT_DP
    )


def test_back_pixels_tobytes_equal_to_diopter_equivalent_depth():
    depth = mixed_depth()
    z_t, front, _, _ = _signed(depth)
    ref = diopter_equivalent_depth(depth, ANCHOR, gain=1.0, z_focus=Z_FOCUS, z_far=Z_FAR)
    keep = ~front
    assert z_t.dtype == np.float32
    assert z_t[keep].tobytes() == ref[keep].tobytes()


def test_side_semantics_edge_cases():
    depth = mixed_depth()
    z_t, front, beyond, stats = _signed(depth)
    # anchor itself (dp == 0): not front
    assert not front[0, 0]
    # farther: not front
    assert not front[0, 1] and not front[2, 1] and not front[2, 3]
    # nearer: front
    assert front[0, 2] and front[0, 3] and front[2, 0] and front[2, 2]
    # tiny positive dp (float64) is front even though z_t collapses to a float32 value
    assert front[1, 0]
    assert abs(float(z_t[1, 0]) - np.float32(Z_FOCUS)) < 1e-6
    # NaN and +-inf are never front and follow today's path (focus distance)
    assert not front[1, 1] and not front[1, 2] and not front[1, 3]
    assert z_t[1, 1] == np.float32(Z_FOCUS)
    assert not beyond[~front].any()
    assert stats["front_px"] == int(front.sum())


def test_front_value_is_nearer_than_focus_and_matches_formula():
    depth = np.array([[1.0, 0.5]], dtype=np.float64)
    z_t, front, beyond, stats = _signed(depth, gain=1.0)
    for j, z in enumerate(depth[0]):
        dp = 1.0 / z - 1.0 / ANCHOR
        want = np.float32(1.0 / (1.0 / Z_FOCUS + dp))
        assert z_t[0, j] == want
        assert z_t[0, j] < np.float32(Z_FOCUS)
    assert front.all()
    assert abs(stats["max_dp"] - (1.0 / 0.5 - 0.5)) < 1e-12
    assert not beyond[0, 0]


def test_gain_scales_front_offset_and_beyond():
    depth = np.array([[0.5]], dtype=np.float64)  # dp = 1.5 D
    _, _, beyond, stats = _signed(depth, gain=1.0)
    assert not beyond.any() and stats["beyond_px"] == 0
    _, _, beyond, stats = _signed(depth, gain=2.0)  # 3.0 D > 2.0 D
    assert beyond.all()
    assert stats["beyond_frac"] == 1.0 and stats["max_dp"] == pytest.approx(3.0)


def test_beyond_flag_but_z_t_not_clamped():
    depth = np.array([[0.1]], dtype=np.float64)  # 10 - 0.5 = 9.5 D
    z_t, front, beyond, _ = _signed(depth)
    assert front.all() and beyond.all()
    want = np.float32(1.0 / (1.0 / Z_FOCUS + 9.5))
    assert z_t[0, 0] == want


def test_no_front_stats_zero():
    depth = np.full((2, 2), 5.0)
    z_t, front, beyond, stats = _signed(depth)
    assert not front.any() and not beyond.any()
    assert stats["front_px"] == 0 and stats["max_dp"] == 0.0 and stats["beyond_frac"] == 0.0
    ref = diopter_equivalent_depth(depth, ANCHOR, gain=1.0, z_focus=Z_FOCUS, z_far=Z_FAR)
    assert z_t.tobytes() == ref.tobytes()


def test_input_not_mutated():
    depth = mixed_depth()
    before = depth.copy()
    _signed(depth)
    assert np.array_equal(depth, before, equal_nan=True)


# ---- linear (Q5, signed for both depth sources) ----

def _lin_depth():
    rng = np.random.default_rng(0)
    d = rng.uniform(0.3, 6.0, size=(20, 24)).astype(np.float32)
    d[3, 3] = np.nan
    return d


TAP = (0.5, 0.5)


def test_linear_back_pixels_equal_apply_tap_focus_shift():
    d = _lin_depth()
    ref, anchor_ref = apply_tap_focus_shift(d, TAP)
    z_t, front, beyond, anchor = signed_tap_focus_shift(d, TAP)
    assert anchor == anchor_ref
    keep = ~front
    assert z_t.dtype == np.float32
    assert z_t[keep].tobytes() == ref[keep].tobytes()
    assert not beyond.any()  # no node list given


def test_linear_front_side_and_magnitude_match_wrapped_value():
    d = _lin_depth()
    ref, anchor = apply_tap_focus_shift(d, TAP)
    z_t, front, _, _ = signed_tap_focus_shift(d, TAP)
    raw = d.astype(np.float32) + np.float32(0.7 - anchor)
    expect_front = np.isfinite(raw) & (raw < np.float32(0.7))
    assert np.array_equal(front, expect_front)
    assert front.any()
    mag_ref = 1.0 / 0.7 - 1.0 / ref[front].astype(np.float64)
    mag_new = 1.0 / z_t[front].astype(np.float64) - 1.0 / 0.7
    assert np.allclose(mag_new, mag_ref, atol=1e-5)
    assert (z_t[front] <= np.float32(0.7)).all()
    assert not front[3, 3]  # NaN is not front


def test_linear_range_to_1_4276_D_and_beyond_count():
    # shifted very negative -> wrapped distance clipped to 1e3 m -> the 1.4276 D maximum
    d = np.full((3, 5), 2.0, dtype=np.float32)
    d[0, 2:] = [-1500.0, 50.0, 3.0]  # first: wrap runs into the 1e3 m clip
    z_t, front, beyond, anchor = signed_tap_focus_shift(
        d, (0.0, 0.99), front_nodes_dp=FRONT_DP
    )
    assert anchor == pytest.approx(2.0)
    mags = 1.0 / z_t.astype(np.float64) - 1.0 / 0.7
    assert front[0, 2]
    assert mags[0, 2] == pytest.approx(1.0 / 0.7 - 1.0 / 1e3, abs=1e-4)
    assert mags[front].max() <= 1.0 / 0.7 - 1.0 / 1e3 + 1e-4
    # 1.4276 D stays within the +2.0 D FH2 range: nothing beyond
    assert beyond.sum() == 0
    # with a short node list the same pixel is beyond
    _, _, beyond2, _ = signed_tap_focus_shift(d, (0.0, 0.99), front_nodes_dp=[0.1, 0.5])
    assert beyond2[0, 2] and beyond2.sum() == int(front.sum() - (mags[front] <= 0.5).sum())


def test_linear_all_nan_has_no_front():
    d = np.full((4, 4), np.nan, dtype=np.float32)
    with pytest.warns(UserWarning):
        z_t, front, beyond, _ = signed_tap_focus_shift(d, TAP)
    assert not front.any() and not beyond.any()
    assert (z_t == np.float32(0.7)).all()


def test_apply_tap_focus_shift_unchanged_signature():
    import inspect

    sig = inspect.signature(apply_tap_focus_shift)
    assert list(sig.parameters) == [
        "depth_m", "tap_xy_norm", "focus_target_m", "fallback_percentile"
    ]
