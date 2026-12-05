"""s35 Tier C (C5): the float64 END-TO-END truth of the switch-ON front
render, built the s33 way (locked-spec-s35-engines.md §3 C5).

``truth_front_render(image, tensor, *, depth_m, front_mask, ...)`` mirrors
``summicron.render.convolve.render`` with ``front_focus=True`` and
``occlusion_compositing="off"`` on a schema-2.0 tensor, replacing EVERY
convolution of the render — the back gather, both V2b masked back gathers,
and the four front calls per active row (colour, coverage, V2c inpaint
colour, V2c inpaint coverage, each with the shared plan's buffers, the
one-row kernel slice ``kf_all[:, j:j+1]``, the read-region indicator and
the front geometry, facts 3-5, exactly the Route A form of
``_engine_tiled.tiled_front_call``) — by ``tests/fixtures/truth.truth_gather``
(read-only import, semantics unchanged), which uses the SAME bank arithmetic
as every engine with float64 one-shot FFTs (truth.py:31-91). The truth
therefore differs from each engine only by convolution round-off.

Plan inputs (``omega``, ``u``, ``w_f``, ``a_f``, ``S``, ``S_b``, the per-pass
bright split, the active-row list, ``kf_all``) come from the SHARED PLAN
(``summicron.render._front._front_plan`` / ``_front_row_buffers``), float32,
as every engine receives them. The TAIL runs in float64 by the INDEPENDENT
``tests/fixtures/front_truth.composite(..., v2c=True)`` (OB-11 clamp, eps,
OB-10 ramp, S / S_b copies), including the V2b ``B_m`` and the V2c ``B_i``
written out in float64. ``front_truth.composite`` matches the product tail
``_front._front_tail`` line for line (t, B-prime, r, mrc, bc, num, den, the
eps floor and the branch copies) — the product is not adapted; the truth
tail is the ruled independent float64 form (that is the point: only
convolution round-off separates truth from engine).

Engine and reference outputs come from ``convolve.render(...)`` called
directly with a v2 tensor dict by the TEST (so the product composite and the
§2.6 gates run); this fixture is the expectation only and runs no gates.
If the reference raises a render-level gate (energy, W1, NaN, Inf) on a
stress case, the TEST reports the case with its numbers as OC-8 — never
dropped silently, never run with a gate disabled.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import binary_dilation

from summicron.render import _front
from summicron.render import convolve
from tests.fixtures import front_truth
from tests.fixtures.truth import truth_gather

_STRUCT3 = np.ones((3, 3), dtype=bool)


def _gather_kw(*, H, W, scaled_ksize, buffers, slab_w, field, kernels,
               kH, kW, pix_scale, defocus_ratios, bright_stamp_gain):
    """The kw dict ``truth_gather`` consumes (exactly its 16 keys,
    tests/fixtures/truth.py:31-91). ``buffers`` is the
    ``(img_padded, img_diffuse_padded, img_bright_padded)`` triple."""
    img_padded, img_diffuse_padded, img_bright_padded = buffers
    return dict(
        H=H, W=W, scaled_ksize=int(scaled_ksize),
        img_padded=img_padded, img_diffuse_padded=img_diffuse_padded,
        img_bright_padded=img_bright_padded,
        radial_frac_map=field["radial_frac_map"],
        r_centers=field["r_centers"], wedge_idx=field["wedge_idx"],
        slab_w=slab_w, defocus_ratios=defocus_ratios,
        kernels=kernels, kH=int(kH), kW=int(kW),
        pix_scale=pix_scale, bright_stamp_gain=bright_stamp_gain,
    )


def truth_front_render(
    image, tensor, *, depth_m, front_mask,
    hdr_source="none", bright_thresh=1e9, bright_pass_region_size=31,
    bright_pass_floor=0.10, bright_pass_norm_pct=99.0,
    bright_stamp_gain=None,
):
    """Float64 end-to-end truth of the switch-ON, occlusion-OFF render.

    Same argument shapes as ``convolve.render`` (the LDR path takes sRGB
    float32 in [0, 1]; ``hdr_source != "none"`` takes extended-linear
    float32, mirroring the render's branch). Returns the composited linear
    ``(H, W, 3)`` float64 array. Every convolution is
    ``tests/fixtures/truth.truth_gather``; every non-convolution item is the
    shared plan's; the tail is ``front_truth.composite`` with ``v2c=True``
    (the OB-11 clamp, the ``_FRONT_EPS`` floor, the OB-10 ramp and the
    S / S_b copies).
    """
    image = np.asarray(image)
    if image.dtype == np.uint8:
        image = image.astype(np.float32) / 255.0
    if hdr_source == "none":
        img_lin = convolve.srgb_to_linear(image.astype(np.float32))
    else:
        img_lin = image.astype(np.float32, copy=False)
    H, W = img_lin.shape[:2]

    if not np.isfinite(bright_thresh):
        raise ValueError(f"bright_thresh must be finite, got {bright_thresh!r}")
    bright_thresh = float(max(bright_thresh, 0.0))

    object_distances_m = tensor.get("object_distances_m")
    if object_distances_m is None:
        raise ValueError("depth_m requires tensor with object_distances_m metadata")
    defocus_ratios_axis = tensor["defocus_ratios"]
    depth_m = np.asarray(depth_m)
    if depth_m.shape != (H, W):
        raise ValueError(f"depth_m shape {depth_m.shape} != (H, W) = {(H, W)}")
    front_block = tensor.get("front")
    if front_block is None:
        raise ValueError("front truth requires a schema-2.0 tensor (front block)")
    focus_od = float(object_distances_m[0])

    # E2 back view (mirror of convolve.py:2568-2581): front pixels enter the
    # back pass at the focus anchor.
    front_mask = np.asarray(front_mask, dtype=bool)
    z_t_signed = np.asarray(depth_m, dtype=np.float32)
    depth_back = np.where(front_mask, np.float32(focus_od),
                          z_t_signed).astype(np.float32)

    kernels = tensor["kernels"]                     # (R, D, kH, kW)
    radial_edges = tensor["radial_edges"]
    defocus_ratios = tensor["defocus_ratios"]
    kH, kW = int(kernels.shape[2]), int(kernels.shape[3])

    # Field maps, exactly as render() builds them (convolve.py:2614-2646).
    cy_opt, cx_opt = (H - 1) / 2.0, (W - 1) / 2.0
    max_radial = float(np.hypot(cy_opt, cx_opt))
    if max_radial < 1e-6:
        radial_frac_map = np.zeros((H, W), dtype=np.float32)
        wedge_idx = np.zeros((H, W), dtype=np.int32)
    else:
        ys_r = np.arange(H, dtype=np.float32) - np.float32(cy_opt)
        xs_r = np.arange(W, dtype=np.float32) - np.float32(cx_opt)
        radial_frac_map = (
            np.hypot(ys_r[:, None], xs_r[None, :]) / np.float32(max_radial)
        ).astype(np.float32)
        theta_map = np.arctan2(ys_r[:, None], xs_r[None, :])
        wedge_idx = ((theta_map + np.pi) / (2 * np.pi)
                     * convolve.N_ANG).astype(np.int32) % convolve.N_ANG
    r_centers = 0.5 * (radial_edges[:-1] + radial_edges[1:])

    # pix_scale / back K (convolve.py:2653-2666).
    corpus_ref = tensor.get("corpus_ref_long_edge")
    if corpus_ref is not None:
        pix_scale = max(H, W) / float(corpus_ref)
    else:
        pix_scale = 1.0
    if pix_scale < 0.95:
        scaled_ksize = max(3, int(round(kH * pix_scale)) | 1)
    else:
        scaled_ksize = kH
    pad = scaled_ksize // 2

    field = dict(radial_frac_map=radial_frac_map, r_centers=r_centers,
                 wedge_idx=wedge_idx)

    # Back-pass padded planes and the region-aware split (convolve.py:2775-2804):
    # non-convolution shared arithmetic, mirrored in float32 as the render
    # computes it; the CONVolutions themselves are all truth_gather below.
    img_padded = np.pad(img_lin, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    lum_padded = (0.2126 * img_padded[..., 0]
                  + 0.7152 * img_padded[..., 1]
                  + 0.0722 * img_padded[..., 2])
    bright_weight = convolve._compute_region_aware_bright_weight(
        lum_padded, bright_thresh,
        bright_pass_region_size, bright_pass_floor, bright_pass_norm_pct,
    )
    bright_mask = bright_weight.astype(np.float32)[..., None]
    img_bright_padded = img_padded * bright_mask
    img_diffuse_padded = img_padded - img_bright_padded

    slab_w = convolve.compute_slab_weights(depth_back, object_distances_m)
    back_kw = _gather_kw(
        H=H, W=W, scaled_ksize=scaled_ksize,
        buffers=(img_padded, img_diffuse_padded, img_bright_padded),
        slab_w=slab_w, field=field, kernels=kernels, kH=kH, kW=kW,
        pix_scale=pix_scale, defocus_ratios=defocus_ratios,
        bright_stamp_gain=bright_stamp_gain)

    # (a) the back gather + the identity snap (convolve.py:2899-2983).
    bd, bb = truth_gather(back_kw)
    output = bd + bb
    dmap = np.interp(depth_back, object_distances_m,
                     defocus_ratios_axis).astype(np.float32)
    alpha = (np.cos(0.5 * np.pi * np.minimum(
        dmap / convolve.D_KNEE_LAYERED, 1.0)) ** 2).astype(np.float32)
    a64 = alpha[..., None].astype(np.float64)
    lin64 = img_lin.astype(np.float64)
    output = a64 * lin64 + (1.0 - a64) * output

    front_any = bool(front_mask.any())
    if not front_any:
        return output

    # --- front partition, Q3 clamp and front dmap (convolve.py:3009-3057). --
    front_slab_weights = _front.front_slab_weights
    od_front = np.asarray(front_block["object_distances_m"], dtype=np.float64)
    od_f_wf = np.concatenate(([focus_od], od_front))
    zt_pre = np.minimum(z_t_signed, np.float32(focus_od)).astype(np.float32)
    _, beyond_f = front_slab_weights(zt_pre, front_mask, od_f_wf)
    zt_w = np.where(beyond_f, np.float32(float(od_front[-1])),
                    zt_pre).astype(np.float32)
    w_f, _ = front_slab_weights(zt_w, front_mask, od_f_wf)
    _od_b = np.asarray(object_distances_m, dtype=np.float64)
    _rat_b = np.asarray(defocus_ratios_axis, dtype=np.float64)
    _x_b = np.abs(1.0 / _od_b - 1.0 / focus_od)
    with np.errstate(divide="ignore", invalid="ignore"):
        _dp = np.maximum(1.0 / zt_w.astype(np.float64) - 1.0 / focus_od, 0.0)
    dmap_f = np.interp(_dp, _x_b, _rat_b)
    _over = _dp > _x_b[-1]
    if _over.any():
        _slope = ((_rat_b[-1] - _rat_b[-2]) / (_x_b[-1] - _x_b[-2]))
        dmap_f = dmap_f.copy()
        dmap_f[_over] = _rat_b[-1] + (_dp[_over] - _x_b[-1]) * _slope
    dmap_f = dmap_f.astype(np.float32)
    alpha_f = (np.cos(0.5 * np.pi * np.minimum(
        dmap_f / convolve.D_KNEE_LAYERED, 1.0)) ** 2).astype(np.float32)

    # Supports (convolve.py:3058-3074): pf from the FRONT box, pb = back pad.
    _front_box = int(front_block["box"])
    front_k = (max(3, int(round(_front_box * pix_scale)) | 1)
               if pix_scale < 0.95 else _front_box)
    pf = front_k // 2
    pb = pad
    S = binary_dilation(front_mask, structure=_STRUCT3,
                        iterations=max(pf, pb) + 1)
    S_b = (binary_dilation(front_mask, structure=_STRUCT3,
                           iterations=pb + 1) & ~front_mask)

    # (b) V2b: the two masked back gathers through truth_gather with the
    # BACK slab_w, the BACK kernels and pb (mirror of _v2b_behind,
    # convolve.py:2101-2146); B_m in float64, written out (spec §3 C5:
    # "including V2b B_m and V2c B_i written out in float64").
    # OB-3 (RULINGS 2026-12-02): V2b's u is the continuous 1 - m*(1 - a_f),
    # built by branch exactly as the product (convolve._v2b_behind).
    u_v2b = np.where(
        front_mask, np.clip(np.asarray(alpha_f, dtype=np.float32), 0.0, 1.0),
        np.float32(1.0)).astype(np.float32)
    u_pad_b = np.pad(u_v2b, ((pb, pb), (pb, pb)), mode="reflect")
    up3_b = u_pad_b[:, :, None]
    img_u = (img_padded * up3_b).astype(np.float32)
    diff_u = (img_diffuse_padded * up3_b).astype(np.float32)
    br_u = (img_bright_padded * up3_b).astype(np.float32)
    u_full = np.empty_like(img_u)
    u_full[..., 0] = u_pad_b
    u_full[..., 1] = u_pad_b
    u_full[..., 2] = u_pad_b
    zero3 = np.zeros_like(img_u)
    col64, col_b64 = truth_gather(dict(
        back_kw,
        img_padded=img_u, img_diffuse_padded=diff_u, img_bright_padded=br_u))
    cov64, _cb64 = truth_gather(dict(
        back_kw,
        img_padded=u_full, img_diffuse_padded=u_full, img_bright_padded=zero3))
    behind = (col64 + col_b64) / np.maximum(
        cov64[..., 0], np.float64(front_truth._V2B_COV_FLOOR))[:, :, None]
    B_m = a64 * lin64 + (1.0 - a64) * behind

    # (c) + (d) the four front calls per active row: buffers, kernel slice,
    # read-region indicator and geometry ALL from the shared plan
    # (_front._front_plan / _front_row_buffers — the by-identity plan inputs
    # every executor receives). The indicator ``slab_w`` is Route A's:
    # truth_gather's ``out * sw`` multiply zeroes everything outside the
    # read region exactly (facts 3/5; tiled_front_call:511-547 does the
    # same with the engine gather).
    v2c = bool(_front._V2C_ENABLED)
    plan = _front._front_plan(
        front_mask=front_mask, img_lin=img_lin,
        back_out=output.astype(np.float32), a_f=alpha_f, w_f=w_f,
        front_block=front_block, S_b=S_b, S=S,
        radial_frac_map=radial_frac_map, r_centers=r_centers,
        wedge_idx=wedge_idx, pix_scale=pix_scale, H=H, W=W,
        bright_thresh=bright_thresh,
        bright_pass_region_size=bright_pass_region_size,
        bright_pass_floor=bright_pass_floor,
        bright_pass_norm_pct=bright_pass_norm_pct,
        bright_stamp_gain=bright_stamp_gain,
        v2c=v2c,
    )
    front_field = dict(radial_frac_map=plan["radial_frac_map"],
                       r_centers=plan["r_centers"],
                       wedge_idx=plan["wedge_idx"])
    F1 = plan["F"] + 1
    dr_front = np.arange(F1, dtype=np.float64)   # unused on the use_idx path
    sw_cc = plan["region_cc"].astype(np.float32)[None, :, :]

    C_F = np.zeros((H, W, 3), dtype=np.float64)
    A_F = np.zeros((H, W), dtype=np.float64)
    col_i = np.zeros((H, W, 3), dtype=np.float64) if v2c else None
    cov_i = np.zeros((H, W), dtype=np.float64) if v2c else None

    def _front_kw(buffers, j, slab_w):
        return _gather_kw(
            H=H, W=W, scaled_ksize=plan["front_scaled"], buffers=buffers,
            slab_w=slab_w, field=front_field,
            kernels=plan["kf_all"][:, j:j + 1], kH=plan["Hf"], kW=plan["Hf"],
            pix_scale=plan["pix_scale"], defocus_ratios=dr_front,
            bright_stamp_gain=plan["bright_stamp_gain"])

    for j in plan["rows"]:
        row = _front._front_row_buffers(plan, j)
        D, Bt = truth_gather(_front_kw(
            (row["col_full"], row["col_diff"], row["col_bright"]), j, sw_cc))
        Dv, _Btv = truth_gather(_front_kw(
            (row["cov_img"], row["cov_img"], row["cov_bright"]), j, sw_cc))
        # §2.1 accumulation: C_F += D_j + Bt_j; A_F += Vcov_j (the coverage
        # call's channel 0; its bright term is 0 by construction).
        C_F += D + Bt
        A_F += Dv[..., 0]
        if v2c:
            sw_v2c = row["region_v2c"].astype(np.float32)[None, :, :]
            Di, Bi = truth_gather(_front_kw(
                (plan["inp_full"], plan["inp_diff"], plan["inp_bright"]),
                j, sw_v2c))
            Vi, _Viv = truth_gather(_front_kw(
                (plan["inp_u3"], plan["inp_u3"], plan["inp_u_bright"]),
                j, sw_v2c))
            # The wj multiply stays in the shared accumulation, as the
            # product does it (§2.1): wj = m * w_f[j].
            wj = (plan["m_f"] * plan["w_f32"][j]).astype(np.float32) \
                .astype(np.float64)
            col_i += wj[..., None] * (Di + Bi)
            cov_i += wj * Vi[..., 0]

    if v2c:
        B_i = col_i / np.maximum(
            cov_i, np.float64(front_truth._V2B_COV_FLOOR))[:, :, None]
        out = front_truth.composite(
            output, C_F, A_F, front_mask, S,
            B_m=B_m, S_b=S_b, v2c=True, B_i=B_i, cov_i=cov_i)
    else:
        out = front_truth.composite(
            output, C_F, A_F, front_mask, S, B_m=B_m, S_b=S_b, v2c=False)
    return out
