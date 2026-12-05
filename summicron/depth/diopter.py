"""Diopter depth->defocus mapping (Q-d, leaf module; numpy only).

Maps unscaled metric LiDAR depth to an *equivalent object distance* on the
tensor's distance axis, so that a pixel with diopter offset ``dp`` from the
focus anchor is rendered like a real object that has the same diopter offset
from the simulated focus distance.  See
``doc/plan/phase2/section20_depth-diopter/locked-spec-Q-d.md`` section 2.2.

No imports from ``summicron.render``: the meters path must stay isolated.
"""
from __future__ import annotations

import numpy as np


def _diopter_offset(depth_m, anchor_m: float, eps_m: float) -> np.ndarray:
    """``|1/z - 1/anchor|`` in float64; non-finite depth -> NaN."""
    d = np.asarray(depth_m, dtype=np.float64)
    inv = 1.0 / np.maximum(d, eps_m)
    inv_a = 1.0 / max(float(anchor_m), eps_m)
    dp = np.abs(inv - inv_a)
    return np.where(np.isfinite(d), dp, np.nan)


def diopter_equivalent_depth(
    depth_m,
    anchor_m: float,
    *,
    gain: float,
    z_focus: float,
    z_far: float,
    eps_m: float = 1e-3,
) -> np.ndarray:
    """Equivalent object distance in ``[z_focus, z_far]`` (float32, same shape).

    ``dp = |1/z - 1/anchor|``; ``e = min(gain * dp, 1/z_focus - 1/z_far)``;
    ``z_t = 1 / max(1/z_focus - e, 1/z_far)``.  Non-finite input pixels map to
    ``z_focus``.  The input is never mutated.
    """
    dp = _diopter_offset(depth_m, anchor_m, eps_m)
    cap = 1.0 / z_focus - 1.0 / z_far
    e = np.minimum(gain * np.nan_to_num(dp, nan=0.0, posinf=np.inf), cap)
    z_t = 1.0 / np.maximum(1.0 / z_focus - e, 1.0 / z_far)
    return z_t.astype(np.float32)


def signed_equivalent_depth(
    depth_m,
    anchor_m: float,
    *,
    gain: float,
    z_focus: float,
    z_far: float,
    front_nodes_dp,
    eps_m: float = 1e-3,
):
    """Signed sibling of :func:`diopter_equivalent_depth` (s35, front of focus).

    Returns ``(z_t, front, beyond, stats)``.

    * ``front`` = finite depth and float64 ``1/z - 1/anchor > 0`` (strict; the
      sign is decided in float64, never from the float32 ``z_t``).  Equal
      diopters, NaN and +-inf depth are not front.
    * Back, focus and non-finite pixels take exactly the value of
      :func:`diopter_equivalent_depth` (tobytes-equal).
    * Front pixels get ``z_t = 1 / (1/z_focus + gain * dp_s)`` as float32
      (an object nearer than ``z_focus``).
    * ``beyond`` = ``front & (gain * dp_s > max(front_nodes_dp))``; those
      pixels keep their true ``z_t`` (nothing is clamped here).
    * ``stats``: ``front_px``, ``front_frac`` (of all pixels), ``max_dp``
      (largest ``gain * dp_s`` over front pixels, 0.0 if none),
      ``beyond_px`` and ``beyond_frac`` (of the front pixels).
    """
    z_t = diopter_equivalent_depth(
        depth_m, anchor_m, gain=gain, z_focus=z_focus, z_far=z_far, eps_m=eps_m
    )
    d = np.asarray(depth_m, dtype=np.float64)
    inv = 1.0 / np.maximum(d, eps_m)
    inv_a = 1.0 / max(float(anchor_m), eps_m)
    dp_s = np.where(np.isfinite(d), inv - inv_a, np.nan)
    with np.errstate(invalid="ignore"):
        front = np.isfinite(dp_s) & (dp_s > 0.0)
    e = gain * np.where(front, dp_s, 0.0)
    if front.any():
        z_front = (1.0 / (1.0 / z_focus + e)).astype(np.float32)
        z_t = np.where(front, z_front, z_t).astype(np.float32)
    nodes = np.asarray(front_nodes_dp, dtype=np.float64)
    dp_max_node = float(nodes.max()) if nodes.size else 0.0
    beyond = front & (e > dp_max_node)
    n_front = int(front.sum())
    n_beyond = int(beyond.sum())
    stats = {
        "front_px": n_front,
        "front_frac": float(n_front) / max(int(front.size), 1),
        "max_dp": float(e[front].max()) if n_front else 0.0,
        "beyond_px": n_beyond,
        "beyond_frac": float(n_beyond) / n_front if n_front else 0.0,
    }
    return z_t, front, beyond, stats


def auto_gain(
    depth_m,
    anchor_m: float,
    *,
    z_focus: float,
    od,
    lo: float = 1.0,
    hi: float = 2.0,
    eps_m: float = 1e-3,
) -> float:
    """Gain putting the 98th-percentile diopter offset at tensor node ``D-3``.

    Flat scene (p98 ~ 0) or no finite pixels returns ``lo``.
    """
    od = np.asarray(od, dtype=np.float64)
    dp_target = 1.0 / z_focus - 1.0 / float(od[-3])
    dp = _diopter_offset(depth_m, anchor_m, eps_m)
    dp = dp[np.isfinite(dp)]
    if dp.size == 0:
        return float(lo)
    p98 = float(np.percentile(dp, 98))
    if p98 < 1e-6:
        return float(lo)
    return float(np.clip(dp_target / p98, lo, hi))
