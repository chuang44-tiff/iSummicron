"""s35 B3: INDEPENDENT float64 scatter truth and layered truth (B3 binding).

locked-spec-s35-composite.md B3 ("The binding truth is a float64 brute-force
per-pixel scatter that imports nothing from the render front module or the
render core internals beyond the tensor loader; its field weights sit at the
OUTPUT pixel (ruling 11.5), and its rotation uses the same
``rot_deg = -(theta + 90 deg)`` written out independently (Skeptic 11).").

Everything here is plain numpy/scipy over raw arrays the caller read with
``np.load`` / passed in. The scatter formula, the zoom / centre-fit /
clip / L1-renorm kernel-build, the ``is_delta`` shortcut, the per-bin and
per-wedge ``< 0.01`` empty-skips, the weight_sum accumulation, the wedge
rotation with the reproduced sign quirk and the region-aware bright split
are rewritten from the published shapes (locked-spec §2.3 + the research-C
formula), NEVER imported from the render package — a renderer bug cannot copy
itself into the expectation. Accumulation is float64 throughout; the kernel
arrays and buffers are built in float32 exactly where the engine builds them
in float32 (so the comparison is round-off, not model).

B4 adds the V2c side: :func:`inpaint` (the OB-1 option-ii masked
normalised gather through the front kernel with the raw ``m * w_f[j]``
output weights and the continuous OB-10 ramp constants) and the
``v2c=True`` branch of :func:`composite` (default ``v2c=False`` keeps
every existing B3 caller on the untouched V2 form). The V2c truth flag is
``v2c=True``; with it, :func:`inpaint` takes the OB-15 continuous behind
mask ``u = 1 - m*(1 - a_f)`` (RULINGS 2026-11-20 STOP-3; ``a_f`` is a
required argument), and :func:`composite` gates on it.

Naming note: this file deliberately never mentions the render module path —
a structural check greps it to prove independence.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import grey_opening
from scipy.ndimage import rotate as ndimage_rotate
from scipy.ndimage import zoom as ndimage_zoom
from scipy.signal import fftconvolve

# Reproduced constants (not imports).
N_ANG = 8
_EMPTY_SKIP_THRESH = 0.01
_BRIGHT_KNEE = 0.20
_FRONT_EPS = 1e-3      # locked-spec-s35-composite.md §2.5 / OB-2
_IS_DELTA_FRAC = 0.5   # _apply_kernel: max > 0.5 * sum
# B4 V2c reproduced constants (written from the published shapes; the
# product's counterparts are the PROVISIONAL OB-2 / OB-10 values).
_V2B_COV_FLOOR = 1e-3        # inpaint coverage floor (OB-2)
_INPAINT_RAMP_LO = 0.01      # OB-10 continuous ramp lower edge
_INPAINT_RAMP_WIDTH = 0.02   # OB-10 continuous ramp width


def rot_deg_for_wedge(a: int) -> float:
    """The rotation of wedge ``a`` written out independently (Skeptic 11):
    ``theta_a = (a + 0.5) * 2pi / 8 - pi``; ``rot_deg = -(theta_a deg + 90)``
    — the sign quirk reproduced, not fixed."""
    theta_a = (a + 0.5) * (2 * np.pi / N_ANG) - np.pi
    return -(theta_a * 180.0 / np.pi + 90.0)


def scaled_kernel(k2d, K: int, pix_scale: float, box: int) -> np.ndarray:
    """float64-typed rewrite of the ``_build_basis_kernel`` tail: a STRICT
    centred delta maps to an exact centred delta at K; otherwise cubic zoom,
    centre-fit crop/pad, clip at 0, L1 renorm (zero-energy fallback puts the
    pre-zoom L1 on the centre). Mirrors the engine's float32 steps."""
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


def is_delta(kernel_base) -> bool:
    """The reproduced ``is_delta`` branch test of ``_apply_kernel`` (float32
    arithmetic, exactly as the engine evaluates it)."""
    k = np.asarray(kernel_base, dtype=np.float32)
    return bool(k.max() > _IS_DELTA_FRAC * k.sum())


def rotate_renorm(kernel_base, a: int) -> np.ndarray:
    """Rotate to wedge ``a``, clip at 0, renorm — the ``_apply_kernel``
    non-delta path, float32 (the engine's own dtype at that step)."""
    r = ndimage_rotate(
        np.asarray(kernel_base, dtype=np.float32), rot_deg_for_wedge(a),
        reshape=False, order=1,
    )
    r = np.maximum(r, 0.0)
    r = r / (r.sum() + np.float32(1e-12))
    return r.astype(np.float32)


def bright_stamp(rotated, gain) -> np.ndarray:
    """The bright-pass stamp of ``_apply_kernel``: ``gain is None`` = peak
    stamp; a float = L1 stamp times ``gain``."""
    r = np.asarray(rotated, dtype=np.float32)
    if gain is None:
        return r / max(float(r.max()), 1e-10)
    return r * np.float32(gain)


def radial_basis(radial_frac_map, r_centers) -> np.ndarray:
    """Per-pixel two-tap linear partition of unity over the radial bins,
    float32 (the engine's ``_radial_basis_weights`` rewritten)."""
    rc = np.asarray(r_centers, dtype=np.float32)
    Nr = int(rc.shape[0])
    rf = np.asarray(radial_frac_map, dtype=np.float32)
    H, W = rf.shape
    if Nr <= 1:
        return np.ones((max(Nr, 1), H, W), dtype=np.float32)
    ri_lo = np.clip(
        np.searchsorted(rc, rf, side="right") - 1, 0, Nr - 2
    ).astype(np.int32)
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


def region_aware_bright_weight(lum_padded, bright_thresh, region_size,
                               region_floor, region_norm_pct) -> np.ndarray:
    """The region-aware bright weight rewritten (float32 at the engine's
    float32 steps): luminance smoothstep over ``[T-K, T+K]`` with
    ``K = _BRIGHT_KNEE``, times the white top-hat anchor-blend."""
    K = _BRIGHT_KNEE
    lum = np.asarray(lum_padded, dtype=np.float32)
    bw_lum = np.clip(
        (lum - (bright_thresh - K)) / (2.0 * K + 1e-12), 0.0, 1.0
    )
    bw_lum = bw_lum * bw_lum * (3.0 - 2.0 * bw_lum)
    if region_size <= 0:
        return bw_lum.astype(np.float32)
    opened = grey_opening(lum, size=int(region_size))
    th = np.maximum(lum - opened, 0.0)
    p = float(np.nanpercentile(th, region_norm_pct))
    th_anchor = max(p if np.isfinite(p) else 0.0, 1e-6)
    th_norm = np.clip(th / th_anchor, 0.0, 1.0)
    th_clipped = region_floor + (1.0 - region_floor) * th_norm
    return (bw_lum * th_clipped).astype(np.float32)


def source_omegas(front_mask, a_f, w_f) -> np.ndarray:
    """The §2.2 source-side snap weights rewritten float64:
    ``omega_0 = m*(a_f + (1-a_f)*w_f0)``, ``omega_j = m*(1-a_f)*w_fj``,
    ``Σ_j omega_j = m``."""
    m = np.asarray(front_mask, dtype=np.float64)
    a = np.asarray(a_f, dtype=np.float64)
    w = np.asarray(w_f, dtype=np.float64)
    F1 = w.shape[0]
    om = np.zeros((F1,) + m.shape, dtype=np.float64)
    om[0] = m * (a + (1.0 - a) * w[0])
    om1 = m * (1.0 - a)
    for j in range(1, F1):
        om[j] = om1 * w[j]
    return om


def _conv(buf2d, kern2d, pad, H, W):
    """mode='same' convolution of the padded buffer, cropped to the frame,
    float64 (brute force in the sense that matters: an independent scipy
    path, not the hoisted float32 spectra)."""
    conv = fftconvolve(
        np.asarray(buf2d, dtype=np.float64),
        np.asarray(kern2d, dtype=np.float64),
        mode="same",
    )
    return conv[pad:pad + H, pad:pad + W]


def scatter_layers(
    img_lin, omega, kernels, *, box, pix_scale, radial_frac_map, r_centers,
    wedge_idx, bright_thresh=1e9, bright_pass_region_size=31,
    bright_pass_floor=0.10, bright_pass_norm_pct=99.0,
    bright_stamp_gain=None, field_at_source=False,
):
    """The §2.3 front layers as an independent float64 per-pixel scatter.

    For every row ``j`` with ``max(omega_j) >= 0.01`` (reproduced empty-skip):
    the colour layer is the radial-basis / wedge scatter of the front-split
    buffers masked after the split (``img*omega_j`` etc.), divided by that
    call's closed-form ``weight_sum`` (only bins/wedges that pass their own
    ``< 0.01`` skip contribute to the sum); the coverage is the same scatter
    of ``omega_j`` through the L1 kernel with the bright (stamp) term at 0,
    divided by the same ``weight_sum``. Field weights (the radial basis and
    the wedge choice) sit at the OUTPUT pixel (ruling 11.5);
    ``field_at_source=True`` builds the mutant that moves them to the source
    (the §B3 mutation "field weights at the source instead of the output").

    Returns ``(C_F, A_F)`` float64 ``(H, W, 3)`` / ``(H, W)``: the summed
    premultiplied colour (diffuse + bright) and the additive coverage.
    ``row_delta`` (row index 0) uses the shared exact delta (D-B10).
    """
    img = np.asarray(img_lin, dtype=np.float32)
    H, W = img.shape[:2]
    om = np.asarray(omega, dtype=np.float32)
    if om.ndim != 3:
        raise ValueError(f"omega must be (F+1, H, W); got {om.shape}")
    F1 = om.shape[0]
    kk = np.asarray(kernels, dtype=np.float32)
    if kk.ndim != 4 or kk.shape[1] != F1:
        raise ValueError(f"kernels shape {kk.shape} incompatible with F+1={F1}")
    box = int(box)
    if pix_scale < 0.95:
        K = max(3, int(round(box * pix_scale)) | 1)
    else:
        K = box
    pad = K // 2

    # The Tier A per-pass front split (§2.3, OB-13 spec default): reflect-pad
    # at pf, then the region-aware bright split of the PADDED luminance.
    img_p = np.pad(
        img, ((pad, pad), (pad, pad), (0, 0)), mode="reflect",
    )
    lum = (
        np.float32(0.2126) * img_p[..., 0]
        + np.float32(0.7152) * img_p[..., 1]
        + np.float32(0.0722) * img_p[..., 2]
    ).astype(np.float32)
    bw = region_aware_bright_weight(
        lum, bright_thresh, bright_pass_region_size,
        bright_pass_floor, bright_pass_norm_pct,
    )
    img_bright = img_p * bw[:, :, None]
    img_diffuse = img_p - img_bright

    basis = radial_basis(radial_frac_map, r_centers)   # (Nr, H, W) float32
    wedge = np.asarray(wedge_idx, dtype=np.int32)
    Nr = basis.shape[0]

    C_F = np.zeros((H, W, 3), dtype=np.float64)
    A_F = np.zeros((H, W), dtype=np.float64)
    for j in range(F1):
        om_j = om[j]
        if float(om_j.max()) < _EMPTY_SKIP_THRESH:
            continue  # row-level empty-skip (Q13 iv)
        om_pad = np.pad(
            om_j, ((pad, pad), (pad, pad)), mode="reflect",
        ).astype(np.float32)
        col_full = img_p * om_pad[:, :, None]
        col_diff = img_diffuse * om_pad[:, :, None]
        col_bright = img_bright * om_pad[:, :, None]

        out_d = np.zeros((H, W, 3), dtype=np.float64)
        out_b = np.zeros((H, W, 3), dtype=np.float64)
        cov = np.zeros((H, W), dtype=np.float64)
        ws = np.zeros((H, W), dtype=np.float64)
        for ri in range(Nr):
            w = basis[ri]
            if float(w.max()) < _EMPTY_SKIP_THRESH:
                continue  # bin-level empty-skip
            w64 = w.astype(np.float64)
            kb = scaled_kernel(kk[ri, j], K, pix_scale, box)
            if field_at_source:
                # MUTANT (locked-spec B3): the radial basis / wedge selection
                # applied at the SOURCE pixel instead of at the output — the
                # weights are folded INTO the (padded) buffers before the
                # convolution and the output-side modulation is gone.
                w_pad = np.pad(w, ((pad, pad), (pad, pad)),
                               mode="reflect").astype(np.float32)
                if is_delta(kb):
                    for c in range(3):
                        out_d[..., c] += _conv(
                            col_full[:, :, c] * w_pad, kb, pad, H, W,
                        )
                    cov += _conv(om_pad * w_pad, kb, pad, H, W)
                    ws += w64
                    continue
                for a in range(N_ANG):
                    sel = (wedge == a).astype(np.float32)
                    sel_pad = np.pad(sel, ((pad, pad), (pad, pad)),
                                      mode="reflect").astype(np.float32)
                    src_w = (w_pad * sel_pad).astype(np.float32)
                    rot = rotate_renorm(kb, a)
                    st = bright_stamp(rot, bright_stamp_gain)
                    for c in range(3):
                        out_d[..., c] += _conv(
                            col_diff[:, :, c] * src_w, rot, pad, H, W,
                        )
                        out_b[..., c] += _conv(
                            col_bright[:, :, c] * src_w, st, pad, H, W,
                        )
                    cov += _conv(om_pad * src_w, rot, pad, H, W)
                    ws += w64 * sel.astype(np.float64)
                continue
            if is_delta(kb):
                if float(w.max()) < _EMPTY_SKIP_THRESH:
                    continue  # unreachable (same test as above)
                for c in range(3):
                    out_d[..., c] += w64 * _conv(
                        col_full[:, :, c], kb, pad, H, W,
                    )
                # the is_delta branch writes nothing to output_bright
                # (full == omega for the coverage call, so this is its L1)
                cov += w64 * _conv(om_pad, kb, pad, H, W)
                ws += w64
            else:
                for a in range(N_ANG):
                    w_ang = (w * (wedge == a)).astype(np.float32)
                    if float(w_ang.max()) < _EMPTY_SKIP_THRESH:
                        continue  # wedge-level skip: adds NO weight either
                    wa64 = w_ang.astype(np.float64)
                    rot = rotate_renorm(kb, a)
                    st = bright_stamp(rot, bright_stamp_gain)
                    for c in range(3):
                        out_d[..., c] += wa64 * _conv(
                            col_diff[:, :, c], rot, pad, H, W,
                        )
                        out_b[..., c] += wa64 * _conv(
                            col_bright[:, :, c], st, pad, H, W,
                        )
                    cov += wa64 * _conv(om_pad, rot, pad, H, W)
                    ws += wa64
        ws_safe = np.maximum(ws, 1e-8)
        C_F += (out_d + out_b) / ws_safe[:, :, None]
        A_F += cov / ws_safe
    return C_F, A_F


def inpaint(
    img_lin, front_mask, omega, w_f, kernels, *, a_f, box, pix_scale,
    radial_frac_map, r_centers, wedge_idx, bright_thresh=1e9,
    bright_pass_region_size=31, bright_pass_floor=0.10,
    bright_pass_norm_pct=99.0, bright_stamp_gain=None,
):
    """The §B4 V2c masked normalised inpaint gather (OB-1 option ii),
    float64, written independently of the render package.

    ``a_f`` is REQUIRED (OB-15, RULINGS 2026-11-20 STOP-3): the behind
    source is the CONTINUOUS mask ``u = 1 - m*(1 - a_f)`` — built by branch
    exactly as the product does, ``u = where(m, clip(a_f,
    float32), 1.0)``: exactly 1.0 outside the front mask even where a_f is
    not finite, and the float32-rounded ``a_f`` on it, so a front light
    over a surface just in front of focus blurs continuously across focus.
    The float32 expression is mirrored byte-for-byte from
    ``_front.front_composite`` (the truth stays float64 elsewhere).

    For every row ``j`` the COLOUR pass activates (``max(omega_j) >= 0.01``
    — the same omega-based empty-skip as :func:`scatter_layers`), the
    BEHIND source ``u`` is scattered through the FRONT kernel at
    node ``j``: colour on ``(img*u, diffuse*u, bright*u)`` (the front split
    masked AFTER the split) and coverage on ``(u, u, u | 0 bright)``, each
    divided by that row's closed-form ``weight_sum`` (only bins/wedges that
    pass their own ``< 0.01`` skip contribute), and accumulated at the
    OUTPUT pixel weighted by ``m * w_f[j]`` — the raw front partition,
    never omega (OB-1 ii). ``row_delta`` (row index 0) uses the shared
    exact delta (D-B10). ``kernels`` is the front block plus the row-0
    delta; passing a mutant block (e.g. back kernels embedded at the
    folded offset) drives the B4 mutant test.

    Returns ``(B_i, cov_i)`` float64 ``(H, W, 3)`` / ``(H, W)``:
    ``B_i = col_i / max(cov_i, _V2B_COV_FLOOR)`` and the inpaint coverage
    ``cov_i`` (NOT clipped — OB-2).
    """
    img = np.asarray(img_lin, dtype=np.float32)
    H, W = img.shape[:2]
    m = np.asarray(front_mask, dtype=np.float64)
    om = np.asarray(omega, dtype=np.float32)
    if om.ndim != 3:
        raise ValueError(f"omega must be (F+1, H, W); got {om.shape}")
    F1 = om.shape[0]
    wf = np.asarray(w_f, dtype=np.float64)
    if wf.shape != om.shape:
        raise ValueError(f"w_f shape {wf.shape} incompatible with omega {om.shape}")
    kk = np.asarray(kernels, dtype=np.float32)
    if kk.ndim != 4 or kk.shape[1] != F1:
        raise ValueError(f"kernels shape {kk.shape} incompatible with F+1={F1}")
    box = int(box)
    if pix_scale < 0.95:
        K = max(3, int(round(box * pix_scale)) | 1)
    else:
        K = box
    pad = K // 2

    # The Tier A per-pass front split (§2.3, OB-13 spec default): reflect-pad
    # at pf, then the region-aware bright split of the PADDED luminance —
    # identical to scatter_layers; the u mask is applied AFTER the split.
    img_p = np.pad(
        img, ((pad, pad), (pad, pad), (0, 0)), mode="reflect",
    )
    lum = (
        np.float32(0.2126) * img_p[..., 0]
        + np.float32(0.7152) * img_p[..., 1]
        + np.float32(0.0722) * img_p[..., 2]
    ).astype(np.float32)
    bw = region_aware_bright_weight(
        lum, bright_thresh, bright_pass_region_size,
        bright_pass_floor, bright_pass_norm_pct,
    )
    img_bright = img_p * bw[:, :, None]
    img_diffuse = img_p - img_bright

    # OB-15 (RULINGS 2026-11-20, STOP-3): the V2c truth uses the continuous
    # behind mask u = 1 - m*(1 - a_f), mirroring the product's float32
    # expression byte-for-byte (branch-built: exactly 1.0 outside m, the
    # float32-rounded clip(a_f) — the ruled 1 - m*(1 - a_f) is a_f on m —
    # on it), so a front light over a surface
    # just in front of focus blurs continuously across focus.
    a_f32 = np.clip(np.asarray(a_f, dtype=np.float32), 0.0, 1.0)
    u1 = a_f32.astype(np.float32)
    u = np.where(m > 0.0, u1.astype(np.float64), 1.0)
    u_pad = np.pad(
        u, ((pad, pad), (pad, pad)), mode="reflect",
    ).astype(np.float32)
    u3 = u_pad[:, :, None]
    col_full = (img_p * u3).astype(np.float32)
    col_diff = (img_diffuse * u3).astype(np.float32)
    col_bright = (img_bright * u3).astype(np.float32)

    basis = radial_basis(radial_frac_map, r_centers)   # (Nr, H, W) float32
    wedge = np.asarray(wedge_idx, dtype=np.int32)
    Nr = basis.shape[0]

    col_i = np.zeros((H, W, 3), dtype=np.float64)
    cov_i = np.zeros((H, W), dtype=np.float64)
    for j in range(F1):
        om_j = om[j]
        if float(om_j.max()) < _EMPTY_SKIP_THRESH:
            continue  # SAME row activation as the colour pass (omega skip)
        out_d = np.zeros((H, W, 3), dtype=np.float64)
        out_b = np.zeros((H, W, 3), dtype=np.float64)
        cov = np.zeros((H, W), dtype=np.float64)
        ws = np.zeros((H, W), dtype=np.float64)
        for ri in range(Nr):
            w = basis[ri]
            if float(w.max()) < _EMPTY_SKIP_THRESH:
                continue  # bin-level empty-skip
            w64 = w.astype(np.float64)
            kb = scaled_kernel(kk[ri, j], K, pix_scale, box)
            if is_delta(kb):
                for c in range(3):
                    out_d[..., c] += w64 * _conv(
                        col_full[:, :, c], kb, pad, H, W,
                    )
                # full == u for the coverage call, so this is its L1
                cov += w64 * _conv(u_pad, kb, pad, H, W)
                ws += w64
            else:
                for a in range(N_ANG):
                    w_ang = (w * (wedge == a)).astype(np.float32)
                    if float(w_ang.max()) < _EMPTY_SKIP_THRESH:
                        continue  # wedge-level skip: adds NO weight either
                    wa64 = w_ang.astype(np.float64)
                    rot = rotate_renorm(kb, a)
                    st = bright_stamp(rot, bright_stamp_gain)
                    for c in range(3):
                        out_d[..., c] += wa64 * _conv(
                            col_diff[:, :, c], rot, pad, H, W,
                        )
                        out_b[..., c] += wa64 * _conv(
                            col_bright[:, :, c], st, pad, H, W,
                        )
                    cov += wa64 * _conv(u_pad, rot, pad, H, W)
                    ws += wa64
        ws_safe = np.maximum(ws, 1e-8)
        wj = m * wf[j]  # OUTPUT-pixel weight, the raw partition on m
        col_i += wj[:, :, None] * ((out_d + out_b) / ws_safe[:, :, None])
        cov_i += wj * (cov / ws_safe)
    B_i = col_i / np.maximum(cov_i, _V2B_COV_FLOOR)[:, :, None]
    return B_i, cov_i


def composite(back_out, C_F, A_F, front_mask, S, B_m=None, S_b=None, *,
              eps=_FRONT_EPS, t_clamp=True, v2c=False, B_i=None,
              cov_i=None):
    """The §2.5 composite. ``t = max(0, 1 - A_F)`` (OB-11 spec default;
    ``t_clamp=False`` selects the literal ``(1 - A_F)``), ``b = 1 - m``,
    evaluated only on ``S`` and copied from ``back_out`` outside it.
    ``B' = B_m`` on ``S_b``, ``back_out`` elsewhere.

    With ``v2c=True`` (B4) the behind term inside ``m`` becomes the
    inpaint ``B_i`` through the continuous OB-10 ramp: ``r =
    clip((cov_i - _INPAINT_RAMP_LO) / _INPAINT_RAMP_WIDTH, 0, 1)``,
    ``bc = b + m*r*cov_i``, ``num = C_F + t*(b*B' + m*r*cov_i*B_i)``,
    ``den = A_F + t*bc``. ``B_i``/``cov_i`` (from :func:`inpaint`) are
    required then; ``v2c=False`` (default) keeps the pre-B4 V2 form."""
    m_bool = np.asarray(front_mask, dtype=bool)
    b = np.where(m_bool, 0.0, 1.0)
    A_F = np.asarray(A_F, dtype=np.float64)
    t = np.maximum(1.0 - A_F, 0.0) if t_clamp else (1.0 - A_F)
    if B_m is not None:
        Bp = np.where(np.asarray(S_b)[:, :, None], B_m, back_out)
    else:
        Bp = back_out
    if v2c:
        if B_i is None or cov_i is None:
            raise ValueError("v2c composite requires B_i and cov_i")
        m_f = np.where(m_bool, 1.0, 0.0)
        r = np.clip(
            (np.asarray(cov_i, dtype=np.float64) - _INPAINT_RAMP_LO)
            / _INPAINT_RAMP_WIDTH,
            0.0, 1.0,
        )
        mrc = m_f * r * np.asarray(cov_i, dtype=np.float64)
        bc = b + mrc
        num = (np.asarray(C_F, dtype=np.float64)
               + t[:, :, None]
               * (b[:, :, None] * Bp
                  + mrc[:, :, None] * np.asarray(B_i, dtype=np.float64)))
        den = A_F + t * bc
    else:
        tb = t * b
        num = np.asarray(C_F, dtype=np.float64) + tb[:, :, None] * Bp
        den = A_F + tb
    out = num / np.maximum(den, float(eps))[:, :, None]
    return np.where(np.asarray(S)[:, :, None], out, back_out)


def layered_truth(back_fold, C_F, A_F):
    """The layered truth: the front group OVER ``render(ff)`` (research C) —
    ``C_F + (1 - A_F) * back`` with the LITERAL ``(1 - A_F)`` (this is a
    truth, not the product; it never carries the OB-11 clamp)."""
    return (np.asarray(C_F, dtype=np.float64)
            + (1.0 - np.asarray(A_F, dtype=np.float64))[:, :, None]
            * np.asarray(back_fold, dtype=np.float64))


def over_truth(back, groups):
    """Per-group OVER truth (G-B13): ``groups`` ordered NEAREST first, each
    ``(C_j, A_j)``; Porter-Duff OVER so a nearer front plane occludes a
    farther one — the inter-object error of ONE additive group (D-B12)."""
    acc = np.asarray(back, dtype=np.float64)
    for C_j, A_j in reversed(list(groups)):
        acc = np.asarray(C_j, dtype=np.float64) \
            + (1.0 - np.asarray(A_j, dtype=np.float64))[:, :, None] * acc
    return acc


def e_metric(out, truth):
    """probe-B0's error metric: ``e = |out - truth| / max(truth, 1)``."""
    d = np.abs(np.asarray(out, dtype=np.float64)
               - np.asarray(truth, dtype=np.float64))
    return d / np.maximum(np.asarray(truth, dtype=np.float64), 1.0)
