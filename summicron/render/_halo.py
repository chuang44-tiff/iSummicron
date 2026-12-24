"""s40 ``back_halo`` helpers (0.5.5, locked-spec-r9.md, amendment r9-A1).

Two parts, both numpy/scipy only (no render imports):

* **H-a, the per-slab source mask.** Inside the back gather a source pixel
  nearer to the focus than the slab it is being blurred into must not spill
  into that slab's kernel. ``mask_weights`` is the smoothstep ratio rule,
  ``coverage_combine`` the coverage division with the unmasked fallback
  (the bright channel is NOT renormalised).
* **H-c, the depth-scaled spill taper.** ``spill_taper`` runs once on the
  final linear output, on a coarse grid ``k = ceil(max(H, W) / 2048)``; at
  ``k == 1`` it is the research prototype ``taper2`` exactly. ``lsf_slope``
  gives the blur growth per diopter from the tensor itself.

Sign convention: ``dsrc = 1/od[0] - 1/depth`` is >= 0 behind the focus and < 0
in front of it; ``sD = 1/depth - 1/od[0]`` (H-c) is its negative.
"""
from __future__ import annotations

import numpy as np

# H-a constants (spec §1): smoothstep over dsrc / D_d in [0.4, 0.6]; the
# coverage floor and the fallback ramp r = clip((cov - 0.01) / 0.02, 0, 1).
MASK_LO = 0.4
MASK_WIDTH = 0.2
COV_FLOOR = 1e-3
COV_RAMP_LO = 0.01
COV_RAMP_WIDTH = 0.02

# H-c constants (spec §1).
TAPER_J_LO = 0.4
TAPER_J_WIDTH = 0.3
TAPER_REACH = 4  # px per coarse cell (reach = 4 k)
_BLOCK = 256

# ``back_halo="auto"`` stays off above this blur growth (``lsf_slope``, sigma px
# at 2048 per diopter; user ruling R-HO, s41). With strong blur the mask removes
# spill the lens really has and the 4 px taper leaves a stair-stepped edge.
# Shipped lenses: 35 / 50 / petzval35 give 6.6 to 9.5, petzval85 gives 17.3.
# An explicit "on" is not affected.
AUTO_MAX_SLOPE = 12.0


def _smoothstep(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


# ---------------------------------------------------------------------------
# H-a
# ---------------------------------------------------------------------------

def slab_depths_diopters(od) -> np.ndarray:
    """``D_d = 1/od[0] - 1/od[d]`` for every node (``D_0 = 0``), float64."""
    od = np.asarray(od, dtype=np.float64)
    return 1.0 / od[0] - 1.0 / od


def mask_weights(dsrc, D_d) -> np.ndarray:
    """Per-slab source mask ``M_d = smoothstep((dsrc / D_d - 0.4) / 0.2)``.

    ``dsrc`` is the (possibly padded) source offset in diopters behind the
    focus, ``D_d > 0`` the slab's own offset. float32 in, float32 out (the
    division is done in float32 for a float32 ``dsrc``, as the tiled research
    prototype did); front pixels (``dsrc <= 0``) get exactly 0.
    """
    dsrc = np.asarray(dsrc)
    if dsrc.dtype != np.float64:
        dsrc = dsrc.astype(np.float32, copy=False)
        D = np.float32(D_d)
    else:
        D = float(D_d)
    t = np.clip((dsrc / D - MASK_LO) / MASK_WIDTH, 0.0, 1.0)
    return (t * t * (3.0 - 2.0 * t)).astype(np.float32)


def coverage_ratio(cov) -> np.ndarray:
    """``r = clip((cov - 0.01) / 0.02, 0, 1)``: 1 where the mask covers."""
    return np.clip((cov - COV_RAMP_LO) / COV_RAMP_WIDTH, 0.0, 1.0)


def coverage_combine(out_m, out_bm, cov, support, fallback):
    """Combine one slab's masked gather with the unmasked fallback.

    ``out_m`` / ``out_bm`` are ``(H, W, 3)`` masked diffuse / bright results
    already divided by the radial weight sum, ``cov`` the ``(H, W)`` masked
    coverage ``conv(M, K)`` (same normalisation), ``support`` a boolean map
    of the pixels that carry slab weight. ``fallback()`` returns the unmasked
    ``(o, ob)`` and is called only if some supported pixel has ``r < 1``.

    * diffuse: ``o = out_m / max(cov, 1e-3)``;
    * bright: ``ob = out_bm`` (NOT renormalised, spec §1);
    * ``o <- r o + (1 - r) o_unmasked``, ``ob <- r ob + (1 - r) ob_unmasked``.
    """
    r = coverage_ratio(cov)
    sc = (1.0 / np.maximum(cov, COV_FLOOR)).astype(np.float32)
    o = out_m * sc[..., None]
    ob = out_bm
    if bool(((r < 1.0) & support).any()):
        u_o, u_ob = fallback()
        r3 = r[..., None]
        o = r3 * o + (1.0 - r3) * u_o
        ob = r3 * ob + (1.0 - r3) * u_ob
    return o.astype(np.float32, copy=False), ob.astype(np.float32, copy=False)


# ---------------------------------------------------------------------------
# H-c
# ---------------------------------------------------------------------------

def lsf_slope(tensor) -> float:
    """``S_2048``: line-spread standard deviation in px at 2048 per diopter.

    ``j = 1 + argmin_d |D_d - 0.3|``; ``lsf`` is the on-axis (radial bin 0)
    slab-``j`` kernel summed over rows; ``S = std(lsf) * 2048 /
    corpus_ref_long_edge / D_j``.
    """
    od = np.asarray(tensor["object_distances_m"], dtype=np.float64)
    D = slab_depths_diopters(od)
    j = 1 + int(np.argmin(np.abs(D[1:] - 0.3)))
    lsf = np.asarray(tensor["kernels"][0, j]).astype(np.float64).sum(axis=0)
    w = lsf / lsf.sum()
    x = np.arange(w.shape[0], dtype=np.float64)
    mu = float((w * x).sum())
    std = float(np.sqrt((w * (x - mu) ** 2).sum()))
    ref = float(tensor["corpus_ref_long_edge"])
    return std * 2048.0 / ref / float(D[j])


def auto_too_strong(slope: float) -> bool:
    """True when ``back_halo="auto"`` must resolve to off for this ``lsf_slope``."""
    return bool(slope > AUTO_MAX_SLOPE)


def taper_scale(H: int, W: int) -> int:
    """Coarse-grid factor ``k = ceil(max(H, W) / 2048)`` (>= 1)."""
    return max(1, -(-int(max(H, W)) // 2048))


def _block_mean(a, k):
    """Mean over k x k blocks; edge blocks average the pixels that exist."""
    H, W = a.shape
    Hc, Wc = -(-H // k), -(-W // k)
    pad = ((0, Hc * k - H), (0, Wc * k - W))
    s = np.pad(a, pad).reshape(Hc, k, Wc, k).sum(axis=(1, 3))
    n = np.pad(np.ones((H, W), np.float64), pad).reshape(Hc, k, Wc, k).sum(axis=(1, 3))
    return s / n


def _axis_weights(n_native, n_coarse, k):
    c = (np.arange(n_native, dtype=np.float64) + 0.5) / k - 0.5
    c = np.clip(c, 0.0, n_coarse - 1.0)
    i0 = np.floor(c).astype(np.int64)
    i1 = np.minimum(i0 + 1, n_coarse - 1)
    return i0, i1, (c - i0).astype(np.float32)


def _upsample(a, H, W, k):
    """Separable bilinear upsample of a coarse map to ``(H, W)`` float32."""
    Hc, Wc = a.shape
    a = a.astype(np.float32)
    y0, y1, fy = _axis_weights(H, Hc, k)
    x0, x1, fx = _axis_weights(W, Wc, k)
    rows = a[y0] * (1.0 - fy)[:, None] + a[y1] * fy[:, None]
    return rows[:, x0] * (1.0 - fx)[None, :] + rows[:, x1] * fx[None, :]


def _blend_region(res, out, near, far, sdc, wJ, s_px, reach, ys, ye, xs, xe, margin):
    """Blend the block ``[ys:ye, xs:xe]`` of ``res`` from ``out``.

    The EDT runs on the block grown by ``margin`` (clipped to the frame);
    ``margin >= reach`` makes ``d`` and the source index exact wherever
    ``d <= reach``, the only place the blend is applied.
    """
    from scipy.ndimage import distance_transform_edt
    from scipy.special import ndtr

    H, W = near.shape
    wy0, wy1 = max(0, ys - margin), min(H, ye + margin)
    wx0, wx1 = max(0, xs - margin), min(W, xe + margin)
    near_w = near[wy0:wy1, wx0:wx1]
    if not near_w.any():
        return
    d, (iy, ix) = distance_transform_edt(~near_w, return_indices=True)
    by0, bx0 = ys - wy0, xs - wx0
    bh, bw = ye - ys, xe - xs
    d = d[by0:by0 + bh, bx0:bx0 + bw]
    iy = iy[by0:by0 + bh, bx0:bx0 + bw]
    ix = ix[by0:by0 + bh, bx0:bx0 + bw]
    sdc_w = sdc[wy0:wy1, wx0:wx1]
    sig = s_px * np.abs(sdc_w[iy, ix])
    a = np.where(sig > 1e-3, ndtr(-(d - 0.5) / np.maximum(sig, 1e-3)), 0.0)
    far_b = far[ys:ye, xs:xe]
    a = np.where(far_b & (d <= reach), a * wJ[ys:ye, xs:xe], 0.0)[..., None]
    nb = out[wy0:wy1, wx0:wx1][iy, ix]
    res[ys:ye, xs:xe] = ((1 - a) * out[ys:ye, xs:xe] + a * nb).astype(np.float32)


def spill_taper(out, depth_m, front_mask, focus_od, s_px, *, k=None):
    """H-c: restore the near layer's own spill on far pixels beside it.

    ``out`` is the final linear ``(H, W, 3)`` output, ``depth_m`` the depth the
    render used (front pixels may carry any value; they are excluded by
    ``front_mask`` and ``sdc = min(sD, 0)``), ``focus_od = od[0]``, ``s_px =
    S_2048 * max(H, W) / 2048``. Returns ``out`` itself when there is no near
    pixel, else a new float32 array. ``k`` overrides the coarse factor.
    """
    from scipy.ndimage import (binary_dilation, maximum_filter, median_filter,
                               minimum_filter)

    H, W = out.shape[:2]
    k = taper_scale(H, W) if k is None else int(k)
    fm = (np.zeros((H, W), bool) if front_mask is None
          else np.asarray(front_mask, bool))
    with np.errstate(divide="ignore", invalid="ignore"):
        sD = 1.0 / np.asarray(depth_m, np.float64) - 1.0 / float(focus_od)
    sdc = np.minimum(sD, 0.0)
    del sD
    sdc_k = sdc if k == 1 else _block_mean(sdc, k)
    ds = median_filter(sdc_k, 5)
    nr = maximum_filter(ds, 15)
    fr_k = minimum_filter(ds, 15)
    J_k = nr - fr_k
    wJ_k = _smoothstep((J_k - TAPER_J_LO) / TAPER_J_WIDTH)
    del ds, nr
    if k == 1:
        fr, J, wJ = fr_k, J_k, wJ_k
    else:
        fr = _upsample(fr_k, H, W, k)
        J = _upsample(J_k, H, W, k)
        wJ = _upsample(wJ_k, H, W, k)
        sdc = sdc.astype(np.float32)
    pos = wJ > 0
    near = pos & (sdc > fr + 0.5 * J) & ~fm
    far = pos & ~near & ~fm
    del fr, J, pos
    if not near.any():
        return out
    reach = TAPER_REACH * k
    res = np.array(out, dtype=np.float32, copy=True)
    if k == 1:
        _blend_region(res, out, near, far, sdc, wJ, s_px, reach, 0, H, 0, W, reach + 2)
        return res
    sel = binary_dilation(wJ_k > 0, structure=np.ones((3, 3), bool))
    for ys in range(0, H, _BLOCK):
        ye = min(H, ys + _BLOCK)
        for xs in range(0, W, _BLOCK):
            xe = min(W, xs + _BLOCK)
            if not sel[ys // k:(ye - 1) // k + 1, xs // k:(xe - 1) // k + 1].any():
                continue
            _blend_region(res, out, near, far, sdc, wJ, s_px, reach,
                          ys, ye, xs, xe, reach + 2)
    return res
