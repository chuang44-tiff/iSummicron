"""s35 A4: front slab weights (c = -z partition, no hidden clamp)."""
from __future__ import annotations

import numpy as np
import pytest

from summicron.render._front import front_slab_weights
from tests.fixtures.signed_depth import FRONT_DP, Z_FOCUS, front_distances_with_focus

OD = front_distances_with_focus()


def _row(z):
    z_t = np.array([z], dtype=np.float32).reshape(1, -1)
    return z_t, np.ones_like(z_t, dtype=bool)


def test_focus_depth_puts_exactly_one_on_focus_row():
    z_t, front = _row([Z_FOCUS])
    w, beyond = front_slab_weights(z_t, front, OD)
    assert w[0, 0, 0] == 1.0
    assert (w[1:] == 0.0).all()
    assert not beyond.any()


def test_node_depths_dominate_own_row_and_partition():
    zs = OD[1:].astype(np.float32)
    z_t, front = _row(zs)
    w, beyond = front_slab_weights(z_t, front, OD)
    assert not beyond.any()
    assert np.allclose(w.sum(axis=0), 1.0, rtol=1e-6)
    for j in range(1, len(OD)):
        # same smoothstep overlap as compute_slab_weights: own row >= 0.5, no row dominates it
        assert w[j, 0, j - 1] >= 0.5 - 1e-6
        assert w[j, 0, j - 1] == w[:, 0, j - 1].max()


def test_partition_of_unity_dense_sweep():
    dp = np.linspace(1e-4, FRONT_DP.max(), 400)
    z_t = (1.0 / (1.0 / Z_FOCUS + dp)).astype(np.float32).reshape(1, -1)
    front = np.ones_like(z_t, dtype=bool)
    w, beyond = front_slab_weights(z_t, front, OD)
    assert not beyond.any()
    assert np.allclose(w.sum(axis=0), 1.0, rtol=1e-6)
    assert (w >= 0).all()


def test_back_pixels_get_zero_weight_so_no_back_row_affected():
    z_t = np.array([[0.7, 0.5, 2.0]], dtype=np.float32)
    front = np.array([[False, True, False]])
    w, beyond = front_slab_weights(z_t, front, OD)
    assert (w[:, 0, 0] == 0).all() and (w[:, 0, 2] == 0).all()
    assert not beyond[0, 0] and not beyond[0, 2]
    assert w[:, 0, 1].sum() == pytest.approx(1.0, rel=1e-6)


def test_beyond_pixels_flagged_and_get_no_hidden_clamp_weight():
    z_beyond = np.float32(1.0 / (1.0 / Z_FOCUS + 3.0))  # 3 D > 2 D nearest node
    z_t = np.array([[z_beyond, OD[-1]]], dtype=np.float32)
    front = np.ones_like(z_t, dtype=bool)
    w, beyond = front_slab_weights(z_t, front, OD)
    assert beyond[0, 0] and not beyond[0, 1]
    assert (w[:, 0, 0] == 0.0).all()  # nothing silently lands on the last slab
    assert w[:, 0, 1].sum() == pytest.approx(1.0, rel=1e-6)


def test_dtype_and_shape():
    z_t, front = _row([0.6, 0.5])
    w, beyond = front_slab_weights(z_t, front, OD)
    assert w.dtype == np.float32 and w.shape == (len(OD), 1, 2)
    assert beyond.dtype == bool


def test_rejects_bad_inputs():
    z_t, front = _row([0.6])
    with pytest.raises(ValueError):
        front_slab_weights(z_t, front, OD[::-1])
    with pytest.raises(ValueError):
        front_slab_weights(z_t, np.ones((2, 2), dtype=bool), OD)
    with pytest.raises(ValueError):
        front_slab_weights(np.array([[2.0]], dtype=np.float32), np.array([[True]]), OD)
