"""s35 A5: INDEPENDENT expectation primitives for the Tier A front pass.

The live/synthetic front tests must not call the renderer's own helpers to
build their expectation (locked-spec-s35.md §3 A5 "Live traced kernels":
"an expectation built by INDEPENDENT test code that reads ``np.load(p)`` in
file order and zooms, rotates (rot_deg) and renormalises ... with the
renderer's radial and wedge weights at that pixel"). This fixture rewrites
those formulas from the published shapes — never importing
``summicron.render.convolve`` — so a bug in the renderer cannot copy itself
into the expectation.

Every function here is plain numpy/scipy over raw arrays (or a path to the
npz; callers pass arrays read with ``np.load(path)`` in file order).
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import rotate as ndimage_rotate
from scipy.ndimage import zoom as ndimage_zoom
from scipy.signal import fftconvolve

N_ANG = 8  # the 0.5.2 wedge count (a reproduced constant, not an import)


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """IEC 61966-2-1 inverse transfer, float32 (rewritten for the tests)."""
    s = np.asarray(srgb, dtype=np.float32)
    return np.where(
        s <= 0.04045,
        s / 12.92,
        np.power((s + 0.055) / 1.055, 2.4),
    ).astype(np.float32)


def radial_and_wedge(H: int, W: int):
    """(radial_frac_map, wedge_idx, max_radial) — the P0.2/P1.0 formulas.

    radial_frac = hypot(y - cy, x - cx) / max_radial with the opt centre
    ((H-1)/2, (W-1)/2); wedge = int((theta + pi) / 2pi * 8) % 8.
    """
    cy = (H - 1) / 2.0
    cx = (W - 1) / 2.0
    max_radial = float(np.hypot(cy, cx))
    ys = np.arange(H, dtype=np.float32) - np.float32(cy)
    xs = np.arange(W, dtype=np.float32) - np.float32(cx)
    radial = (
        np.hypot(ys[:, None], xs[None, :]) / np.float32(max_radial)
    ).astype(np.float32)
    theta = np.arctan2(ys[:, None], xs[None, :])
    wedge = ((theta + np.pi) / (2 * np.pi) * N_ANG).astype(np.int32) % N_ANG
    return radial, wedge, max_radial


def r_centers(radial_edges) -> np.ndarray:
    """Bin centres of the (R+1,) radial_edges — the edge-midpoint quirk kept."""
    e = np.asarray(radial_edges, dtype=np.float64)
    return 0.5 * (e[:-1] + e[1:])


def radial_bracket(rf_val: float, r_centers_arr):
    """[(ri, weight), ...] — the two-tap linear bracket at one field radius."""
    rc = np.asarray(r_centers_arr, dtype=np.float32)
    Nr = int(rc.shape[0])
    v = np.float32(rf_val)
    lo = int(np.clip(np.searchsorted(rc, v, side="right") - 1, 0, Nr - 2))
    hi = lo + 1
    span = float(rc[hi]) - float(rc[lo])
    t = 0.0 if span < 1e-12 else float(
        np.clip((float(v) - float(rc[lo])) / span, 0.0, 1.0)
    )
    out = []
    if 1.0 - t > 0.0:
        out.append((lo, 1.0 - t))
    if t > 0.0:
        out.append((hi, t))
    return out


def pou_weights(c_val: float, grid_ascending) -> list[tuple[int, float]]:
    """Smoothstep partition-of-unity weights of ONE scalar coordinate.

    Same shape as ``compute_slab_weights`` / ``front_slab_weights`` (rise
    ``t^2(3-2t)`` on [foot, peak], flat 1 between peaks, fall ``(1-t)^2(3 -
    2(1-t))``), finally normalised.  Endpoint clamps exist so far-off
    coordinates land fully on the end rows (the back partition needs them;
    the front caller clamps beyond pixels itself, per Q3, and never relies
    on them).  Returns only (row, weight) pairs with weight > 0.
    """
    g = np.asarray(grid_ascending, dtype=np.float32)
    G = int(g.shape[0])
    c = np.float32(c_val)
    w = np.zeros(G, dtype=np.float64)
    for d in range(G):
        l_foot = float(g[d - 1]) if d > 0 else float(g[0])
        l_peak = float(g[d])
        r_peak = float(g[d + 1]) if d + 1 < G else float(g[-1])
        r_foot = float(g[d + 2]) if d + 2 < G else float(g[-1])
        val = 0.0
        if l_peak > l_foot and (c >= l_foot and c < l_peak):
            t = float(np.clip((float(c) - l_foot) / (l_peak - l_foot), 0.0, 1.0))
            val = t * t * (3.0 - 2.0 * t)
        if c >= l_peak and c <= r_peak:
            val = 1.0
        if r_foot > r_peak and (c > r_peak and c <= r_foot):
            t = float(np.clip((float(c) - r_peak) / (r_foot - r_peak), 0.0, 1.0))
            u = 1.0 - t
            val = u * u * (3.0 - 2.0 * u)
        if d == 0 and c < g[0]:
            val = 1.0
        if d == G - 1 and c > g[-1]:
            val = 1.0
        w[d] = val
    s = float(w.sum())
    if s <= 0.0:
        return []
    return [(d, w[d] / s) for d in range(G) if w[d] > 0.0]


def scaled_kernel(k2d, K: int, pix_scale: float, box: int) -> np.ndarray:
    """Zoom / centre-fit / clip / L1-renorm of one raw tensor kernel slice.

    The ``_build_basis_kernel`` tail, rewritten: a STRICT centred delta maps
    to ``_make_delta(K)``; otherwise cubic zoom, centre crop/pad to K, clip
    at 0, renorm (zero-energy fallback puts the pre-zoom L1 on the centre).
    """
    kb = np.asarray(k2d, dtype=np.float32)
    if kb.shape != (box, box):
        raise ValueError(f"kernel slice shape {kb.shape} != ({box}, {box})")
    if pix_scale >= 0.95:
        return kb
    nz = np.argwhere(kb != 0)
    if (
        len(nz) == 1
        and int(nz[0][0]) == box // 2
        and int(nz[0][1]) == box // 2
        and np.isfinite(kb[box // 2, box // 2])
        and kb[box // 2, box // 2] > 0
    ):
        d = np.zeros((K, K), dtype=np.float32)
        d[K // 2, K // 2] = 1.0
        return d
    pre_zoom_l1 = float(kb.sum())
    z = ndimage_zoom(kb, pix_scale, order=3).astype(np.float32)
    zh, zw = z.shape
    if zh != K or zw != K:
        tmp = np.zeros((K, K), dtype=np.float32)
        cy, cx = zh // 2, zw // 2
        sy = max(0, cy - K // 2)
        sx = max(0, cx - K // 2)
        ey = min(zh, sy + K)
        ex = min(zw, sx + K)
        dy = (K - (ey - sy)) // 2
        dx = (K - (ex - sx)) // 2
        tmp[dy:dy + (ey - sy), dx:dx + (ex - sx)] = z[sy:ey, sx:ex]
        z = tmp
    z = np.maximum(z, 0.0)
    ksum = z.sum()
    if ksum > 1e-10:
        z = z / ksum
    else:
        z = np.zeros((K, K), dtype=np.float32)
        z[K // 2, K // 2] = pre_zoom_l1
    return z.astype(np.float32)


def rot_deg_for_wedge(a: int) -> float:
    """The renderer's rotation for wedge ``a`` (sign quirk reproduced)."""
    theta_a = (a + 0.5) * (2 * np.pi / N_ANG) - np.pi
    return -(theta_a * 180.0 / np.pi + 90.0)


def rotate_renorm(k2d, a: int) -> np.ndarray:
    """Rotate to wedge ``a``'s orientation, clip, renorm (as ``_apply_kernel``)."""
    r = ndimage_rotate(
        np.asarray(k2d, dtype=np.float32), rot_deg_for_wedge(a),
        reshape=False, order=1,
    )
    r = np.maximum(r, 0.0)
    r = r / (r.sum() + 1e-12)
    return r


def mirror_pad(img_lin: np.ndarray, K: int) -> np.ndarray:
    """The renderer's reflect pad with pad = K // 2."""
    pad = K // 2
    return np.pad(
        np.asarray(img_lin, dtype=np.float32),
        ((pad, pad), (pad, pad), (0, 0)), mode="reflect",
    )


def conv_at(img_padded: np.ndarray, kern: np.ndarray, y: int, x: int) -> np.ndarray:
    """(3,) value of ``fftconvolve(img_pad, kern, mode='same')`` at (y+pad, x+pad)."""
    pad = int(kern.shape[0]) // 2
    out = np.empty(3, dtype=np.float64)
    for c in range(3):
        conv = fftconvolve(img_padded[:, :, c], kern, mode="same")
        out[c] = float(conv[pad + y, pad + x])
    return out.astype(np.float32)


def expected_point_light(
    img_lin: np.ndarray, yx: tuple[int, int], *, rows, kernel_provider,
    box: int, K: int, pix_scale: float, radial_edges, yx_wedge: int,
    alpha_snap: float,
) -> np.ndarray:
    """Expected LINEAR output at the single affected pixel ``yx`` of a
    point-light scene, per the Tier A gather semantics (weights at the
    output): ``out(yx) = alpha*img + (1-alpha) * sum_j w_j * conv(img,
    rot_{a(yx)}(K_j))`` with the per-row two-tap radial bracket.

    ``rows`` = list of ``(weight, row_index)`` (weight > 0).  Row index
    ``None`` means the focus delta (exact identity kernel).
    ``kernel_provider(row_index, ri)`` returns the raw ``(box, box)`` kernel.
    ``alpha_snap`` is the identity-snap alpha to apply at ``yx``.
    """
    y, x = int(yx[0]), int(yx[1])
    rc = r_centers(radial_edges)
    H, W = img_lin.shape[:2]
    radial_map, _, _ = radial_and_wedge(H, W)
    bracket = radial_bracket(float(radial_map[y, x]), rc)
    img_pad = mirror_pad(img_lin, K)
    wsum = float(sum(bw for (_, bw) in bracket))
    if wsum <= 0.0:
        raise ValueError("empty radial bracket")
    gathered = np.zeros(3, dtype=np.float64)
    for w_row, row_idx in rows:
        if float(w_row) < 0.01:  # row-level empty-skip (reproduced)
            continue
        row_val = np.zeros(3, dtype=np.float64)
        if row_idx is None:
            # Focus delta: _apply_kernel takes the is_delta branch — no
            # rotation, no wedge split; the delta conv is the (hoisted FFT
            # round-off-free ideal of the) image value at the pixel.
            row_val = np.asarray(img_lin[y, x], dtype=np.float64)
        else:
            for ri, bw in bracket:
                raw = kernel_provider(row_idx, ri)
                base = scaled_kernel(raw, K, pix_scale, box)
                if base.max() > 0.5 * base.sum():
                    # The engine's is_delta carve-out (documented in
                    # _apply_kernel/_build_image_fft_state): a zoomed spike
                    # is convolved UNROTATED, with no wedge split. Same
                    # expression, same float32 array, same rule as the back
                    # engine - reproduced, not imported.
                    row_val += bw * conv_at(img_pad, base, y, x)
                else:
                    rot = rotate_renorm(base, yx_wedge)
                    row_val += bw * conv_at(img_pad, rot, y, x)
        row_val /= wsum
        gathered += float(w_row) * row_val
    snapped = alpha_snap * np.asarray(img_lin[y, x], dtype=np.float64) \
        + (1.0 - alpha_snap) * gathered
    return snapped.astype(np.float32)
