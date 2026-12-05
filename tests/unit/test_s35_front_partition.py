"""FrontPartition (native-memory fix, RULINGS 2026-12-02): every row is
byte-equal to the stack of front_slab_weights, the full array view too, and
omega rows / the active-row list do not depend on which form is passed."""
import numpy as np
import pytest

from summicron.render import _front as fr


def _scene(seed=0, h=37, w=29):
    rng = np.random.default_rng(seed)
    od = np.array([0.7, 0.62, 0.55, 0.47, 0.4, 0.33], dtype=np.float64)
    z = rng.uniform(0.3, 0.7, size=(h, w)).astype(np.float32)
    front = rng.random((h, w)) < 0.6
    return z, front, od


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_rows_are_byte_equal_to_the_stack(seed):
    z, front, od = _scene(seed)
    stack, _ = fr.front_slab_weights(z, front, od)
    part = fr.FrontPartition(z, front, od)
    assert part.shape == stack.shape and part.ndim == 3
    for j in (3, 0, 5, 1, 1, 4, 2):          # out of order, repeated
        assert part[j].tobytes() == stack[j].tobytes()
    assert np.asarray(part).tobytes() == stack.tobytes()
    assert np.asarray(part, dtype=np.float32).tobytes() == stack.tobytes()


def test_omega_rows_equal_for_both_forms():
    z, front, od = _scene(3)
    stack, _ = fr.front_slab_weights(z, front, od)
    part = fr.FrontPartition(z, front, od)
    a = np.random.default_rng(9).uniform(0, 1, front.shape).astype(np.float32)
    full = fr.front_source_weights(front, a, part)
    assert full.tobytes() == fr.front_source_weights(front, a, stack).tobytes()
    for j in range(stack.shape[0]):
        assert (fr.front_source_weight_row(front, a, part, j).tobytes()
                == full[j].tobytes())


def test_validation_matches_the_stack_builder():
    z, front, od = _scene(4)
    with pytest.raises(ValueError):
        fr.FrontPartition(z, front[:-1], od)
    with pytest.raises(ValueError):
        fr.FrontPartition(z, front, od[::-1])
    part = fr.FrontPartition(z, front, od)
    with pytest.raises(IndexError):
        part[len(od)]
