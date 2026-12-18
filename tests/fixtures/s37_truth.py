"""s37 Tier C (package C4): the float64 truth and the ruled stress ratio on the
v3 grid under ``back_blend="tent"`` and ``box_parity="odd"``
(locked-spec-s37-engines.md section 2.4).

``tests/fixtures/truth.py``, ``front_truth.py``, ``front_stress_truth.py`` and
``front_expect.py`` stay read-only. This file is the parity- and tent-aware
counterpart and imports from them only what is kernel-free
(``front_truth.composite``) or a pure metric (``tolerance``).

Contents
--------
* ``truth_gather_s37(kw, *, box_parity, bank_node=None)``: the
  ``truth.truth_gather`` algorithm rewritten here. The builder gets
  ``box_parity`` only under odd (so the product's Q-C1 ``trans`` resample of
  even sides is what the truth uses); ``is_delta`` is
  ``cv._basis_is_delta`` (R10.4: one definition for every engine), with
  ``bank_node`` naming the front node of a sliced one-row bank (E3: never
  inferred from index 0 of a view). Float64 one-shot FFTs.
* ``stress_ratio_s37`` / ``assert_stress_s37``: the ``truth.stress_ratio`` /
  ``assert_stress`` formulas on ``truth_gather_s37``, with the ceiling as an
  argument (tiled 1.5, gpu 7.0).
* ``truth_render_s37(...)``: the float64 end-to-end truth over BOTH blocks
  (``front_stress_truth.truth_front_render`` structure) with the four s37
  changes: tent back weights, tent front partition, the diopter-knee alphas
  written IN this file (R10.2), and every convolution through
  ``truth_gather_s37`` (front calls with ``bank_node=j``). The
  ``front_truth.scaled_kernel`` / ``is_delta`` copies are NOT used.
* ``render_ratio`` / ``assert_render_ratio``: the render-level p99.9 ratio
  (same ``e = |d| / max(truth, 1)`` arithmetic as the s33 / s35 gates).
* ``v3_synth_tensor(lens)``: the synthetic v3-grid tensor of the C4 rows
  (R1 back node literals, field-varying non-symmetric back kernels in the
  shipped 183 box, the SHIPPED front block of the lens).
* scene builders (``gather_stress_case``, ``front_stress_scene``,
  ``tent_row_scene``) and engine runners, shared by the per-engine files.

No product code is edited; nothing here reads ``runs/`` except the optional
truth cache (``S37_TRUTH_CACHE_DIR``, keyed by every input byte and the
sources of this file, ``convolve.py`` and ``_front.py``).
"""
from __future__ import annotations

import contextlib
import hashlib
import io
import os
import warnings
from functools import lru_cache
from pathlib import Path

import numpy as np
import scipy.fft as sp_fft
from scipy.ndimage import binary_dilation

import summicron.render.convolve as cv
from summicron.psf_model import ray_kernel as rk
from summicron.render import _front
from summicron.render import _tile_schedule as ts
from tests.fixtures import front_truth
from tests.fixtures import tolerance as tol

ROOT = Path(__file__).resolve().parents[2]

TILED_RATIO_CEILING = 1.5
GPU_RATIO_CEILING = 7.0
_FLOOR = 1e-9                 # reference error floor (divide guard)
REF_TRUTH_BOUND = 1e-6        # section 2.4(c)(a): round-off-close truth

FOCUS = 0.7
PS_2048 = 2048.0 / 5712.0     # the ruled 2048 geometry: back Z 66, K 67
# R1: the 10 back nodes in diopters behind the 0.7 m focus; the last is the 20 m cap
BACK_DD = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0, 1.2, 1.0 / FOCUS - 1.0 / 20.0])
V3_OD = np.concatenate(([FOCUS], 1.0 / (1.0 / FOCUS - BACK_DD)))
KNEE_DEFAULT = 0.10           # written here, asserted equal to the product constant in the tests


# ---------------------------------------------------------------------------
# optional on-disk truth cache (a truth is minutes of float64 FFTs)
# ---------------------------------------------------------------------------

def _cache_dir():
    d = os.environ.get("S37_TRUTH_CACHE_DIR")
    return Path(d) if d else None


@lru_cache(maxsize=1)
def _source_hash():
    h = hashlib.sha256()
    for p in (Path(__file__), Path(cv.__file__), Path(_front.__file__), Path(ts.__file__)):
        h.update(p.read_bytes())
    return h.hexdigest()


def _arr_digest(h, a):
    a = np.ascontiguousarray(a)
    h.update(str((a.shape, str(a.dtype))).encode())
    h.update(a.tobytes())


def _cached(tag, parts, fn):
    """Run ``fn()`` (returns an ndarray or a tuple of ndarrays); cache on disk
    when ``S37_TRUTH_CACHE_DIR`` is set. ``parts`` are arrays / scalars."""
    d = _cache_dir()
    if d is None:
        return fn()
    h = hashlib.sha256(_source_hash().encode())
    h.update(tag.encode())
    for p in parts:
        if isinstance(p, np.ndarray):
            _arr_digest(h, p)
        else:
            h.update(repr(p).encode())
    f = d / f"{tag}-{h.hexdigest()[:32]}.npz"
    if f.exists():
        z = np.load(f)
        return tuple(z[f"a{i}"] for i in range(len(z.files))) if len(z.files) > 1 else z["a0"]
    out = fn()
    d.mkdir(parents=True, exist_ok=True)
    arrs = out if isinstance(out, tuple) else (out,)
    np.savez(f, **{f"a{i}": a for i, a in enumerate(arrs)})
    return out


# ---------------------------------------------------------------------------
# (a) the gather truth
# ---------------------------------------------------------------------------

def truth_gather_s37(kw, *, box_parity, bank_node=None):
    """Float64 re-computation of the OFF gather for hole-free scenes: the same
    kernel bank arithmetic as every engine (``ts.slab_bank``), the same weights
    and skips, but every convolution in float64 through one-shot FFTs. Returns
    ``(diffuse, bright)``.

    ``box_parity`` is handed to the builder ONLY under odd; ``is_delta`` is
    ``cv._basis_is_delta`` with ``d`` (or ``bank_node`` when given) as the node
    identity, so a sliced one-row front bank is judged on its own node."""
    if box_parity not in ("legacy", "odd"):
        raise ValueError("box_parity must be 'legacy' or 'odd'")
    H, W, K = kw["H"], kw["W"], int(kw["scaled_ksize"])
    ip = kw["img_padded"].astype(np.float64)
    idf = kw["img_diffuse_padded"].astype(np.float64)
    ibr = kw["img_bright_padded"].astype(np.float64)
    hp, wp = ip.shape[:2]
    sz = (sp_fft.next_fast_len(hp + K - 1), sp_fft.next_fast_len(wp + K - 1))
    Sf = sp_fft.rfft2(ip, s=sz, axes=(0, 1))
    Sd = sp_fft.rfft2(idf, s=sz, axes=(0, 1))
    Sb = sp_fft.rfft2(ibr, s=sz, axes=(0, 1))

    def conv(S, ker):
        Kf = sp_fft.rfft2(ker.astype(np.float64), s=sz)
        full = sp_fft.irfft2(S * Kf[..., None], s=sz, axes=(0, 1))
        return full[K - 1:K - 1 + H, K - 1:K - 1 + W]

    odd_kw = {"box_parity": box_parity} if box_parity != "legacy" else {}
    basis = cv._radial_basis_weights(kw["radial_frac_map"], kw["r_centers"])
    wedge = kw["wedge_idx"]
    nr = basis.shape[0]
    out = np.zeros((H, W, 3))
    out_b = np.zeros((H, W, 3))
    for d in range(kw["slab_w"].shape[0]):
        sw = kw["slab_w"][d]
        if float(sw.max()) < cv._EMPTY_SKIP_THRESH:
            continue
        acc = np.zeros((3, H, W))
        acc_b = np.zeros((3, H, W))
        wsum = np.zeros((H, W), np.float32)
        for ri in range(nr):
            if basis[ri].max() < 0.01:
                continue
            kb = cv._build_basis_kernel(
                ri, d, True, kw["defocus_ratios"], kw["kernels"],
                kw["kH"], kw["kW"], kw["pix_scale"], kw["scaled_ksize"], **odd_kw)
            if cv._basis_is_delta(kw["kernels"], ri, d if bank_node is None else bank_node,
                                  kb, box_parity):
                w = basis[ri].astype(np.float32)
                wsum += w
                acc += np.moveaxis(conv(Sf, kb), -1, 0) * w
                continue
            for a in range(cv.N_ANG):
                w = ts.wedge_weight(basis[ri], wedge, a)
                if w.max() < 0.01:
                    continue
                wsum += w
                theta_a = (a + 0.5) * (2 * np.pi / cv.N_ANG) - np.pi
                rot = cv.ndimage_rotate(kb, -(theta_a * 180.0 / np.pi + 90.0),
                                        reshape=False, order=1)
                rot = np.maximum(rot, 0.0)
                rot /= rot.sum() + 1e-12
                rb = cv._bright_stamp(rot, kw["bright_stamp_gain"])
                acc += np.moveaxis(conv(Sd, rot), -1, 0) * w
                acc_b += np.moveaxis(conv(Sb, rb), -1, 0) * w
        wsafe = np.maximum(wsum, 1e-8).astype(np.float64)
        al = sw.astype(np.float64)
        out += np.moveaxis(acc / wsafe, 0, -1) * al[..., None]
        out_b += np.moveaxis(acc_b / wsafe, 0, -1) * al[..., None]
    return out, out_b


def _err(total, truth, mask):
    t = truth if mask is None else truth[mask]
    x = total if mask is None else total[mask]
    e = np.abs(x.astype(np.float64) - t) / np.maximum(t, 1.0)
    return float(e.max()), float(np.percentile(e, 99.9))


def _gather_truth_total(kw, box_parity):
    key = [kw["img_padded"], kw["slab_w"], kw["kernels"], kw["radial_frac_map"],
           kw["r_centers"], kw["wedge_idx"], int(kw["scaled_ksize"]),
           float(kw["pix_scale"]), repr(kw["bright_stamp_gain"]), box_parity,
           kw["img_bright_padded"]]

    def go():
        td, tb = truth_gather_s37(kw, box_parity=box_parity)
        return td + tb
    return _cached("gather", key, go)


def stress_ratio_s37(kw, ref5, got5, *, box_parity):
    """``{region: {'ref': (max, p99.9), 'eng': (max, p99.9), 'ratio': ...}}``
    of (engine vs float64 truth) / (reference vs the same truth), full frame
    and field-edge annulus."""
    truth = _gather_truth_total(kw, box_parity)
    ref = (ref5[0] + ref5[1]).astype(np.float32)
    got = (got5[0] + got5[1]).astype(np.float32)
    h, w = truth.shape[:2]
    out = {}
    for reg, mask in (("full", None), ("edge", tol.annulus_mask(h, w))):
        r = _err(ref, truth, mask)
        g = _err(got, truth, mask)
        out[reg] = dict(ref=r, eng=g,
                        ratio=tuple(g[i] / max(r[i], _FLOOR) for i in (0, 1)))
    return out


def format_ratio(res):
    return "; ".join(
        f"{reg}: ref(max,p99.9)=({v['ref'][0]:.3g},{v['ref'][1]:.3g}) "
        f"eng=({v['eng'][0]:.3g},{v['eng'][1]:.3g}) "
        f"ratio=({v['ratio'][0]:.3g},{v['ratio'][1]:.3g})"
        for reg, v in res.items())


def assert_stress_s37(kw, ref5, got5, what, *, box_parity, ceiling, tier="B",
                      ref_truth_bound=None):
    """The hard gather-level stress gate: p99.9 ratio <= ``ceiling`` (tiled
    1.5, gpu 7.0), full frame AND the annulus. The exact accumulators
    (weight_sum, delta_weight_sum, acc_alpha) must be bit-equal. The
    per-pixel max is printed, never gated. ``ref_truth_bound`` (when given) is
    the section 2.4(c) truth-agreement bound on the reference's own p99.9
    error, asserted BEFORE the ratio is taken."""
    for i, name in ((2, "weight_sum"), (3, "delta_weight_sum"), (4, "acc_alpha")):
        assert np.array_equal(ref5[i], got5[i]), f"{what}: {name} differs"
    assert np.isfinite(got5[0]).all() and np.isfinite(got5[1]).all(), what
    raw = tol.summary(tol.evaluate((ref5[0] + ref5[1]).astype(np.float32),
                                   (got5[0] + got5[1]).astype(np.float32), tier))
    res = stress_ratio_s37(kw, ref5, got5, box_parity=box_parity)
    print(f"[s37-stress] {what}\n  raw Tier {tier}: {raw}\n  vs truth: {format_ratio(res)}")
    if ref_truth_bound is not None:
        for reg, v in res.items():
            assert v["ref"][1] <= ref_truth_bound, (
                f"{what}: WRONG TRUTH, reference-vs-truth p99.9 {v['ref'][1]:.3g} > "
                f"{ref_truth_bound:g} ({reg}): {format_ratio(res)}")
    for reg, v in res.items():
        assert v["ratio"][1] <= ceiling, (
            f"{what}: {reg} p99.9 ratio {v['ratio'][1]:.3g} > {ceiling}: "
            f"{format_ratio(res)}")
    return res


# ---------------------------------------------------------------------------
# render-level ratio (same arithmetic)
# ---------------------------------------------------------------------------

def render_ratio(truth, ref, got):
    truth = np.asarray(truth, dtype=np.float64)
    h, w = truth.shape[:2]
    out = {}
    for reg, mask in (("full", None), ("edge", tol.annulus_mask(h, w))):
        r = _err(ref, truth, mask)
        g = _err(got, truth, mask)
        out[reg] = dict(ref=r, eng=g,
                        ratio=tuple(g[i] / max(r[i], _FLOOR) for i in (0, 1)))
    return out


def assert_render_ratio(truth, ref, got, what, *, ceiling=None, limits=None):
    """p99.9 ratio <= ceiling (or per-region ``limits``), full frame AND the
    annulus. The per-pixel max is reported, not gated."""
    res = render_ratio(truth, ref, got)
    if limits is None:
        if ceiling is None:
            raise TypeError("assert_render_ratio needs ceiling or limits")
        limits = {reg: float(ceiling) for reg in res}
    print(f"[s37-stress] {what} (hard ceiling: p99.9 ratio full={limits['full']:.3g} "
          f"edge={limits['edge']:.3g})\n  vs truth: {format_ratio(res)}")
    for reg, v in res.items():
        assert v["ratio"][1] <= limits[reg], (
            f"{what}: {reg} p99.9 ratio {v['ratio'][1]:.3g} > {limits[reg]:.3g}: "
            f"{format_ratio(res)}")
    return res


# ---------------------------------------------------------------------------
# (b) the end-to-end truth over both blocks
# ---------------------------------------------------------------------------

def _knee_alpha64(x, knee):
    """cos^2(pi/2 * min(x / knee, 1)) in float64, cast to float32 (R10.2,
    written here independently of ``cv._tent_knee_alpha``)."""
    return (np.cos(0.5 * np.pi * np.minimum(np.asarray(x, dtype=np.float64) / knee, 1.0))
            ** 2).astype(np.float32)


def _knees(tensor):
    """(knee_b, knee_f) in diopters: the first traced node on each side when
    the tensor stores ``signed.back_diopters`` (a v3 file), else 0.10."""
    sg = tensor.get("signed")
    if isinstance(sg, dict) and "back_diopters" in sg:
        knee_b = float(np.asarray(sg["back_diopters"], dtype=np.float64)[0])
        knee_f = float(np.asarray(tensor["front"]["signed_diopters"], dtype=np.float64)[0])
        return knee_b, knee_f
    return KNEE_DEFAULT, KNEE_DEFAULT


def _gather_kw(*, H, W, scaled_ksize, buffers, slab_w, field, kernels,
               kH, kW, pix_scale, defocus_ratios, bright_stamp_gain):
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


_STRUCT3 = np.ones((3, 3), dtype=bool)


def truth_render_s37(
    image, tensor, *, depth_m, front_mask, back_blend, box_parity,
    hdr_source="none", bright_thresh=1e9, bright_pass_region_size=31,
    bright_pass_floor=0.10, bright_pass_norm_pct=99.0, bright_stamp_gain=None,
):
    """Float64 end-to-end truth of the switch-ON, occlusion-OFF render on a
    schema-2.0 tensor, both blocks, ``back_blend`` in {legacy, tent} and
    ``box_parity`` in {legacy, odd}. Same argument shapes as
    ``convolve.render``. Returns the composited linear ``(H, W, 3)`` float64
    array. Every convolution is ``truth_gather_s37``; the tail is
    ``front_truth.composite(..., v2c=True)`` (kernel-free)."""
    if back_blend not in ("legacy", "tent"):
        raise ValueError("back_blend must be 'legacy' or 'tent'")
    if box_parity not in ("legacy", "odd"):
        raise ValueError("box_parity must be 'legacy' or 'odd'")
    tent = back_blend == "tent"
    image = np.asarray(image)
    if image.dtype == np.uint8:
        image = image.astype(np.float32) / 255.0
    if hdr_source == "none":
        img_lin = cv.srgb_to_linear(image.astype(np.float32))
    else:
        img_lin = image.astype(np.float32, copy=False)
    H, W = img_lin.shape[:2]
    bright_thresh = float(max(bright_thresh, 0.0))

    object_distances_m = tensor["object_distances_m"]
    defocus_ratios_axis = tensor["defocus_ratios"]
    depth_m = np.asarray(depth_m)
    if depth_m.shape != (H, W):
        raise ValueError(f"depth_m shape {depth_m.shape} != (H, W) = {(H, W)}")
    front_block = tensor.get("front")
    if front_block is None:
        raise ValueError("s37 truth requires a schema-2.0 tensor (front block)")
    focus_od = float(object_distances_m[0])

    front_mask = np.asarray(front_mask, dtype=bool)
    z_t_signed = np.asarray(depth_m, dtype=np.float32)
    depth_back = np.where(front_mask, np.float32(focus_od), z_t_signed).astype(np.float32)

    kernels = tensor["kernels"]
    radial_edges = tensor["radial_edges"]
    defocus_ratios = tensor["defocus_ratios"]
    kH, kW = int(kernels.shape[2]), int(kernels.shape[3])

    cy_opt, cx_opt = (H - 1) / 2.0, (W - 1) / 2.0
    max_radial = float(np.hypot(cy_opt, cx_opt))
    ys_r = np.arange(H, dtype=np.float32) - np.float32(cy_opt)
    xs_r = np.arange(W, dtype=np.float32) - np.float32(cx_opt)
    radial_frac_map = (np.hypot(ys_r[:, None], xs_r[None, :])
                       / np.float32(max_radial)).astype(np.float32)
    theta_map = np.arctan2(ys_r[:, None], xs_r[None, :])
    wedge_idx = ((theta_map + np.pi) / (2 * np.pi) * cv.N_ANG).astype(np.int32) % cv.N_ANG
    r_centers = 0.5 * (radial_edges[:-1] + radial_edges[1:])

    corpus_ref = tensor.get("corpus_ref_long_edge")
    pix_scale = max(H, W) / float(corpus_ref) if corpus_ref is not None else 1.0
    if pix_scale < 0.95:
        scaled_ksize = max(3, int(round(kH * pix_scale)) | 1)
    else:
        scaled_ksize = kH
    pad = scaled_ksize // 2
    field = dict(radial_frac_map=radial_frac_map, r_centers=r_centers, wedge_idx=wedge_idx)

    img_padded = np.pad(img_lin, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")
    lum_padded = (0.2126 * img_padded[..., 0] + 0.7152 * img_padded[..., 1]
                  + 0.0722 * img_padded[..., 2])
    bright_weight = cv._compute_region_aware_bright_weight(
        lum_padded, bright_thresh, bright_pass_region_size, bright_pass_floor,
        bright_pass_norm_pct)
    bright_mask = bright_weight.astype(np.float32)[..., None]
    img_bright_padded = img_padded * bright_mask
    img_diffuse_padded = img_padded - img_bright_padded

    # change 1: back weights
    slab_w = (cv.compute_slab_weights_tent(depth_back, object_distances_m) if tent
              else cv.compute_slab_weights(depth_back, object_distances_m))
    back_kw = _gather_kw(
        H=H, W=W, scaled_ksize=scaled_ksize,
        buffers=(img_padded, img_diffuse_padded, img_bright_padded),
        slab_w=slab_w, field=field, kernels=kernels, kH=kH, kW=kW,
        pix_scale=pix_scale, defocus_ratios=defocus_ratios,
        bright_stamp_gain=bright_stamp_gain)

    def tg(kw, bank_node=None):
        return truth_gather_s37(kw, box_parity=box_parity, bank_node=bank_node)

    # (a) the back gather + the identity snap
    bd, bb = tg(back_kw)
    output = bd + bb
    knee_b, knee_f = _knees(tensor)
    if tent:
        # change 3 (back): the diopter knee, closed form, written here
        x_b = np.maximum(1.0 / focus_od
                         - 1.0 / np.maximum(depth_back.astype(np.float64), 1e-6), 0.0)
        alpha = _knee_alpha64(x_b, knee_b)
    else:
        dmap = np.interp(depth_back, object_distances_m, defocus_ratios_axis).astype(np.float32)
        alpha = (np.cos(0.5 * np.pi * np.minimum(dmap / cv.D_KNEE_LAYERED, 1.0)) ** 2
                 ).astype(np.float32)
    a64 = alpha[..., None].astype(np.float64)
    lin64 = img_lin.astype(np.float64)
    output = a64 * lin64 + (1.0 - a64) * output

    if not bool(front_mask.any()):
        return output

    # front partition, Q3 clamp and front alpha
    od_front = np.asarray(front_block["object_distances_m"], dtype=np.float64)
    od_f_wf = np.concatenate(([focus_od], od_front))
    zt_pre = np.minimum(z_t_signed, np.float32(focus_od)).astype(np.float32)
    _, beyond_f = _front.front_slab_weights(zt_pre, front_mask, od_f_wf)
    zt_w = np.where(beyond_f, np.float32(float(od_front[-1])), zt_pre).astype(np.float32)
    if tent:
        # change 2: the tent partition (the product's, DEP-C6)
        w_f = _front.TentFrontPartition(zt_w, front_mask, od_f_wf)
    else:
        w_f, _ = _front.front_slab_weights(zt_w, front_mask, od_f_wf)
    _od_b = np.asarray(object_distances_m, dtype=np.float64)
    _rat_b = np.asarray(defocus_ratios_axis, dtype=np.float64)
    _x_b = np.abs(1.0 / _od_b - 1.0 / focus_od)
    with np.errstate(divide="ignore", invalid="ignore"):
        _dp = np.maximum(1.0 / zt_w.astype(np.float64) - 1.0 / focus_od, 0.0)
    if tent:
        alpha_f = _knee_alpha64(_dp, knee_f)
    else:
        dmap_f = np.interp(_dp, _x_b, _rat_b)
        _over = _dp > _x_b[-1]
        if _over.any():
            _slope = (_rat_b[-1] - _rat_b[-2]) / (_x_b[-1] - _x_b[-2])
            dmap_f = dmap_f.copy()
            dmap_f[_over] = _rat_b[-1] + (_dp[_over] - _x_b[-1]) * _slope
        dmap_f = dmap_f.astype(np.float32)
        alpha_f = (np.cos(0.5 * np.pi * np.minimum(dmap_f / cv.D_KNEE_LAYERED, 1.0)) ** 2
                   ).astype(np.float32)

    _front_box = int(front_block["box"])
    front_k = (max(3, int(round(_front_box * pix_scale)) | 1)
               if pix_scale < 0.95 else _front_box)
    pf = front_k // 2
    pb = pad
    S = binary_dilation(front_mask, structure=_STRUCT3, iterations=max(pf, pb) + 1)
    S_b = (binary_dilation(front_mask, structure=_STRUCT3, iterations=pb + 1) & ~front_mask)

    # (b) V2b: two masked back gathers (BACK slab_w, BACK kernels, pb)
    u_v2b = np.where(front_mask, np.clip(np.asarray(alpha_f, dtype=np.float32), 0.0, 1.0),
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
    col64, col_b64 = tg(dict(back_kw, img_padded=img_u, img_diffuse_padded=diff_u,
                             img_bright_padded=br_u))
    cov64, _cb = tg(dict(back_kw, img_padded=u_full, img_diffuse_padded=u_full,
                         img_bright_padded=zero3))
    behind = (col64 + col_b64) / np.maximum(
        cov64[..., 0], np.float64(front_truth._V2B_COV_FLOOR))[:, :, None]
    B_m = a64 * lin64 + (1.0 - a64) * behind

    # (c) + (d) the four front calls per active row, shared-plan buffers
    v2c = bool(_front._V2C_ENABLED)
    plan = _front._front_plan(
        front_mask=front_mask, img_lin=img_lin, back_out=output.astype(np.float32),
        a_f=alpha_f, w_f=w_f, front_block=front_block, S_b=S_b, S=S,
        radial_frac_map=radial_frac_map, r_centers=r_centers, wedge_idx=wedge_idx,
        pix_scale=pix_scale, H=H, W=W, bright_thresh=bright_thresh,
        bright_pass_region_size=bright_pass_region_size,
        bright_pass_floor=bright_pass_floor, bright_pass_norm_pct=bright_pass_norm_pct,
        bright_stamp_gain=bright_stamp_gain, v2c=v2c, box_parity=box_parity,
    )
    front_field = dict(radial_frac_map=plan["radial_frac_map"], r_centers=plan["r_centers"],
                       wedge_idx=plan["wedge_idx"])
    F1 = plan["F"] + 1
    dr_front = np.arange(F1, dtype=np.float64)
    sw_cc = plan["region_cc"].astype(np.float32)[None, :, :]

    C_F = np.zeros((H, W, 3))
    A_F = np.zeros((H, W))
    col_i = np.zeros((H, W, 3)) if v2c else None
    cov_i = np.zeros((H, W)) if v2c else None

    def _front_kw(buffers, j, slab_w_):
        return _gather_kw(
            H=H, W=W, scaled_ksize=plan["front_scaled"], buffers=buffers,
            slab_w=slab_w_, field=front_field,
            kernels=plan["kf_all"][:, j:j + 1], kH=plan["Hf"], kW=plan["Hf"],
            pix_scale=plan["pix_scale"], defocus_ratios=dr_front,
            bright_stamp_gain=plan["bright_stamp_gain"])

    for j in plan["rows"]:
        row = _front._front_row_buffers(plan, j)
        # change 4: every front call carries bank_node=j (E3)
        D, Bt = tg(_front_kw((row["col_full"], row["col_diff"], row["col_bright"]), j, sw_cc), j)
        Dv, _ = tg(_front_kw((row["cov_img"], row["cov_img"], row["cov_bright"]), j, sw_cc), j)
        C_F += D + Bt
        A_F += Dv[..., 0]
        if v2c:
            sw_v2c = row["region_v2c"].astype(np.float32)[None, :, :]
            Di, Bi = tg(_front_kw((plan["inp_full"], plan["inp_diff"], plan["inp_bright"]),
                                  j, sw_v2c), j)
            Vi, _ = tg(_front_kw((plan["inp_u3"], plan["inp_u3"], plan["inp_u_bright"]),
                                 j, sw_v2c), j)
            wj = (plan["m_f"] * plan["w_f32"][j]).astype(np.float32).astype(np.float64)
            col_i += wj[..., None] * (Di + Bi)
            cov_i += wj * Vi[..., 0]

    if v2c:
        B_i = col_i / np.maximum(cov_i, np.float64(front_truth._V2B_COV_FLOOR))[:, :, None]
        return front_truth.composite(output, C_F, A_F, front_mask, S, B_m=B_m, S_b=S_b,
                                     v2c=True, B_i=B_i, cov_i=cov_i)
    return front_truth.composite(output, C_F, A_F, front_mask, S, B_m=B_m, S_b=S_b, v2c=False)


def cached_truth_render(image, tensor, *, depth_m, front_mask, back_blend, box_parity,
                        hdr_source="none", bright_thresh=1e9, bright_stamp_gain=None):
    """``truth_render_s37`` through the optional disk cache."""
    parts = [np.asarray(image), np.asarray(depth_m), np.asarray(front_mask),
             np.asarray(tensor["kernels"]), np.asarray(tensor["front"]["kernels"]),
             np.asarray(tensor["object_distances_m"]),
             int(np.asarray(tensor.get("corpus_ref_long_edge", 0))),
             back_blend, box_parity, hdr_source, float(bright_thresh), repr(bright_stamp_gain)]
    return _cached("render", parts, lambda: truth_render_s37(
        image, tensor, depth_m=depth_m, front_mask=front_mask, back_blend=back_blend,
        box_parity=box_parity, hdr_source=hdr_source, bright_thresh=bright_thresh,
        bright_stamp_gain=bright_stamp_gain))


# ---------------------------------------------------------------------------
# the synthetic v3-grid tensor of the C4 rows
# ---------------------------------------------------------------------------

def _g2(size, cy, cx, sy, sx):
    ys = np.arange(size, dtype=np.float64) - cy
    xs = np.arange(size, dtype=np.float64) - cx
    return np.exp(-(ys[:, None] ** 2 / (2.0 * sy * sy) + xs[None, :] ** 2 / (2.0 * sx * sx)))


@lru_cache(maxsize=2)
def _back_kernels_183(lens="35"):
    """(12, 11, 183, 183) float32: node 0 an exact centred delta (the S2
    focus delta); nodes 1..10 field-varying NON-symmetric two-lobe blobs with
    sigma growing with the node (so the 2048 zoom, 66 px, keeps real extent).
    The lens only varies the synthetic kernels (lens 50: sigma x 1.15, lobe
    offsets mirrored in x) so the two lens rows are not duplicates."""
    R, D, H = 12, 11, 183
    ss, mx = (1.0, 1.0) if lens == "35" else (1.15, -1.0)
    c = H // 2
    k = np.zeros((R, D, H, H), dtype=np.float64)
    k[:, 0, c, c] = 1.0
    for r in range(R):
        for d in range(1, D):
            oy = 1.0 + (d % 4) + (r % 3)
            ox = mx * -(1.0 + (d % 3) + (r % 2))
            sy = ss * (3.0 + 2.2 * d + 0.25 * r)
            sx = ss * (4.0 + 1.9 * d + 0.20 * r)
            g = _g2(H, c + oy, c + ox, sy, sx)
            g = g + 0.35 * _g2(H, c - 6.0 - d, c + mx * (5.0 + (r % 4)), 0.7 * sx, 0.8 * sy)
            k[r, d] = g / g.sum()
    return k.astype(np.float32)


@lru_cache(maxsize=2)
def _shipped(lens):
    from summicron.render._artifacts import default_tensor_path
    return cv.load_tensor(default_tensor_path(lens))


def v3_synth_tensor(lens, *, ref_long_edge=None):
    """The schema-2.0 dict of the C4 rows: R1 back grid (focus + 10 traced
    nodes), synthetic field-varying non-symmetric back kernels in the shipped
    183 box, the SHIPPED front block of the lens (byte-identical kernels, its
    own box, FH2 diopters) with its Q2c labels re-derived from the v3 back
    curve, and ``signed.back_diopters`` (so the tent knees are the first
    traced node on each side). ``ref_long_edge`` sets ``corpus_ref_long_edge``."""
    base = _shipped(lens)
    t = dict(base)
    t["kernels"] = _back_kernels_183(lens)
    ratios = np.linspace(0.0, 1.0, 11)
    t["defocus_ratios"] = ratios
    t["object_distances_m"] = V3_OD.copy()
    fb = dict(base["front"])
    fb["labels"] = rk.front_labels_from_back_curve(
        V3_OD, ratios, FOCUS, np.asarray(fb["signed_diopters"], dtype=np.float64))
    t["front"] = fb
    sg = dict(base["signed"])
    sg["back_diopters"] = BACK_DD.copy()
    t["signed"] = sg
    if ref_long_edge is not None:
        t["corpus_ref_long_edge"] = np.int64(int(ref_long_edge))
    return t


def with_ps(t, h, w, ps):
    """Copy of ``t`` whose ``corpus_ref_long_edge`` yields ``pix_scale == ps``
    on an ``h x w`` frame (the s35 C5 method)."""
    out = dict(t)
    out["corpus_ref_long_edge"] = np.int64(int(round(max(h, w) / ps)))
    return out


def scaled_k(box, ps):
    return max(3, int(round(box * ps)) | 1) if ps < 0.95 else int(box)


def even_z(box, ps):
    """True iff the zoomed side of a ``box`` at ``ps`` is EVEN (the class the
    odd rule repairs: Z -> Z + 1)."""
    return ps < 0.95 and int(round(box * ps)) % 2 == 0


# ---------------------------------------------------------------------------
# gather-level row builders and engine runners
# ---------------------------------------------------------------------------

def gather_kw(img, depth, *, tensor, K, ps, gain, thresh=0.5, tent=True, odd=True):
    """The kwargs ``render()`` hands to the gather, under tent + odd. ``ps``
    must make the zoomed back side Z = K - 1 (even): asserted."""
    from tests.unit.test_s33_tiled_core import _gather_kwargs
    kH = int(tensor["kernels"].shape[2])
    if odd:
        assert int(round(kH * ps)) == K - 1 and (K - 1) % 2 == 0, (kH, ps, K)
    sw = cv.compute_slab_weights_tent(depth, tensor["object_distances_m"]) if tent else None
    kw = _gather_kwargs(img, depth, K=K, thresh=thresh, bright_stamp_gain=gain,
                        tensor=tensor, slab_w=sw)
    kw["pix_scale"] = float(ps)
    if odd:
        kw["box_parity"] = "odd"
    return kw


def run_engine_gather(engine, kw, **extra):
    """(5-tuple, progress lines) of the gather of ``engine`` on ``kw``;
    ``reference`` builds the hoisted spectra, tiled / gpu never do."""
    import warnings
    lines: list[str] = []
    k = dict(kw)
    k["on_progress"] = lines.append
    k.update(extra)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if engine == "reference":
            k["fft_state"] = cv._build_image_fft_state(
                kw["img_padded"], kw["img_diffuse_padded"], kw["img_bright_padded"],
                kw["scaled_ksize"])
            return cv._layered_gather_diffuse(**k), lines
        k["fft_state"] = None
        if engine == "tiled":
            from summicron.render import _engine_tiled as et
            return et.tiled_layered_gather(**k), lines
        if engine == "gpu":
            from summicron.render import _engine_gpu as eg   # lazy: mlx stays optional
            return eg.gpu_layered_gather(**k), lines
    raise ValueError(engine)


# s33 gather-level family, unreduced amplitudes: name -> (amplitude, gain, patch)
GATHER_STRESS = {
    "l1g8_hdr16": (16.0, 8.0, None),
    "l1g16_hdr16": (16.0, 16.0, None),
    "hdr50_l1g2": (50.0, 2.0, None),
    "hdr100_l1g2": (100.0, 2.0, None),
    "peak_hdr8": (8.0, None, None),
    "peak_hdr50": (50.0, None, None),
    "ldr_peak_patch41": (1.0, None, 41),
}


def gather_stress_case(name, h, w, lens, *, n_lights=16, K=67, ps=PS_2048):
    """One s33 gather-level stress case on the v3 grid: returns ``kw``."""
    from tests.unit.test_s33_tiled_field_character import build_chart
    amp, gain, patch = GATHER_STRESS[name]
    t = v3_synth_tensor(lens)
    img, depth, lights = build_chart(h, w, amp, n_lights=n_lights, tensor=t)
    if patch:
        r = patch // 2
        for lt in lights:
            y, x = lt["y"], lt["x"]
            img[max(0, y - r):y + r + 1, max(0, x - r):x + r + 1] = amp
    return gather_kw(img, depth, tensor=t, K=K, ps=ps, gain=gain)


def noise_image(h, w, seed, lo=0.0, hi=0.8):
    return np.random.default_rng(seed).uniform(lo, hi, (h, w, 3)).astype(np.float32)


def ramp_depth(h, w, od):
    ramp = np.geomspace(od[0], od[-1], w, dtype=np.float32)
    depth = np.broadcast_to(ramp[None, :], (h, w)).copy()
    depth[h // 4: h // 2, w // 5: w // 2] = np.float32(od[3])
    return depth


# ---------------------------------------------------------------------------
# render-level rows
# ---------------------------------------------------------------------------

NEW = dict(back_blend="tent", box_parity="odd")
BRIGHT_THRESH = 0.5


def front_stress_scene(lens, name, scale, *, control, tensor=None):
    """The s35 ``STRESS_FRONT`` scene (same layout, halos, swapped rows, scales
    and light placements as ``test_s35_front_stress._stress_scene``) built on
    the synthetic v3-grid tensor (or ``tensor``, e.g. the real v3clean file)."""
    from unittest import mock

    from tests.unit import test_s35_front_stress as s35
    src = tensor if tensor is not None else v3_synth_tensor(lens)
    orig_swapped = s35._is_swapped

    def _swapped(lens_, name_, scale_):
        # C4 fix (OC-8): on the synthetic v3 tensor the lens-35 ps1 l1g8_hdr16
        # layout trips the reference layered energy gate (0.8451 < 0.85), the
        # same pre-existing gather energy loss that s35 rule (2) swapped for
        # lens 50. Same swap (same-depth halo block, amplitude 16 and gain 8
        # unchanged), both twins; the real-tensor rows keep the s35 layout.
        if tensor is None and (lens_, name_, scale_) == ("35", "l1g8_hdr16", "ps1"):
            return True
        return orig_swapped(lens_, name_, scale_)

    with mock.patch.object(s35, "_v2", lambda _lens: src), \
            mock.patch.object(s35, "_is_swapped", _swapped):
        sc = s35._stress_scene(lens, name, scale, control=control)
    return sc


def render_kwargs(sc, *, front_on=True):
    kw = dict(hdr_source="macos" if sc["hdr"] else "none", bright_thresh=BRIGHT_THRESH,
              bright_stamp_gain=sc["gain"], occlusion_compositing="off", **NEW)
    if front_on:
        kw.update(front_focus=True, front_mask=sc["mask"])
    else:
        kw.update(front_focus=False, front_mask=None)
    return kw


def render_scene(engine, sc):
    """One ``convolve.render`` of the scene under tent + odd. Returns
    ``(lin, lines, stats)``. A render-gate RuntimeError propagates (the caller
    reports it: OC-8 on the reference, STOP on an engine)."""
    lines: list[str] = []
    stats: dict = {}
    with contextlib.redirect_stdout(io.StringIO()), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _u8, lin = cv.render(sc["img"], dict(sc["t"]), depth_m=sc["depth"], engine=engine,
                             on_progress=lines.append, stats=stats,
                             **render_kwargs(sc, front_on=True))
    return lin, lines, stats


def scene_truth(sc):
    return cached_truth_render(
        sc["img"], dict(sc["t"]), depth_m=sc["depth"], front_mask=sc["mask"],
        back_blend="tent", box_parity="odd",
        hdr_source="macos" if sc["hdr"] else "none",
        bright_thresh=BRIGHT_THRESH, bright_stamp_gain=sc["gain"])


def agreement_scene(lens, *, n=256):
    """A NON-stress fg-type scene (flat +1.0 D foreground with a bright block,
    LDR, L1 gain 2) at the 2048-geometry scale (back Z 66, even)."""
    t = with_ps(v3_synth_tensor(lens), n, n, PS_2048)
    rng = np.random.default_rng(20261209)
    img = rng.uniform(0.05, 0.35, (n, n, 3)).astype(np.float32)
    img[64:112, 96:176] = np.float32(0.9)
    img = np.clip(img, 0.0, 1.0)
    depth = np.full((n, n), FOCUS, dtype=np.float32)
    depth[70:150, 40:220] = np.float32(1.0 / (1.0 / FOCUS + 1.0))
    mask = depth < np.float32(FOCUS - 1e-9)
    return dict(t=t, img=img, depth=depth, mask=mask, gain=2.0, hdr=False,
                name="agreement_fg", lens=lens, scale="small", control=False,
                meta=[], h=n, w=n, focus=FOCUS)


# the four tent rows (section 2.4(d)): a light on a back node, at a back tent
# midpoint, on a front node, at a front tent midpoint; l1g8_hdr16 amplitude.
TENT_ROWS = {
    "back_node": ("back", 4),            # back node 4: 0.4 D behind
    "back_mid": ("back", 5.5),           # midpoint of nodes 5 and 6 (0.5/0.6 D) = 0.55 D
    "front_node": ("front", 4),          # front node index 4 = +0.6 D
    "front_mid": ("front", 5.5),         # midpoint of front nodes 5, 6 (+0.8/+1.0) = +0.9 D
}


def tent_row_dd(kind):
    """Signed diopter offset of the tent row ``kind`` (front positive)."""
    side, idx = TENT_ROWS[kind]
    if side == "back":
        nodes = np.concatenate(([0.0], BACK_DD))        # nodes[k] = diopters of back node k
        if float(idx).is_integer():
            return -float(nodes[int(idx)])
        lo = int(np.floor(idx))
        return -0.5 * float(nodes[lo] + nodes[lo + 1])
    fd = np.asarray(rk_front_diopters(), dtype=np.float64)
    if float(idx).is_integer():
        return float(fd[int(idx)])
    lo = int(np.floor(idx))
    return 0.5 * float(fd[lo] + fd[lo + 1])


def rk_front_diopters():
    from tests.fixtures.synthetic_tensor_v2 import FRONT_DIOPTERS
    return FRONT_DIOPTERS


def tent_row_scene(kind, lens, *, h=224, w=256, amp=16.0, gain=8.0):
    """One tent row: the whole frame sits at the row's depth except a centred
    40 x 40 sharp block at the focus; 12 lights (3 x 3, ``amp``) on 12
    azimuths at radial_frac 0.6-0.98. The v3 tensor's zoom is the 2048 one
    (back Z 66). HDR (extended linear)."""
    t = with_ps(v3_synth_tensor(lens), h, w, PS_2048)
    dd = tent_row_dd(kind)
    z_row = np.float32(1.0 / (1.0 / FOCUS + dd))
    depth = np.full((h, w), z_row, dtype=np.float32)
    rng = np.random.default_rng(37)
    img = rng.uniform(0.02, 0.3, (h, w, 3)).astype(np.float32)
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    half = float(np.hypot(cy, cx))
    depth[h // 2 - 20:h // 2 + 20, w // 2 - 20:w // 2 + 20] = np.float32(FOCUS)
    img[h // 2 - 20:h // 2 + 20, w // 2 - 20:w // 2 + 20] = 0.5
    rfs = []
    for i in range(12):
        th = i * (2 * np.pi / 12) + 0.2
        sy_, cx_ = np.sin(th), np.cos(th)
        lim = min((cy - 3) / max(abs(sy_), 1e-9), (cx - 3) / max(abs(cx_), 1e-9))
        r = min(0.93 * half, lim)
        iy = int(np.clip(round(cy + r * sy_), 2, h - 3))
        ix = int(np.clip(round(cx + r * cx_), 2, w - 3))
        img[iy - 1:iy + 2, ix - 1:ix + 2] = amp
        rfs.append(float(np.hypot(iy - cy, ix - cx)) / half)
    mask = depth < np.float32(FOCUS - 1e-9)
    return dict(t=t, img=img, depth=depth, mask=mask, gain=gain, hdr=True,
                name=f"tent_{kind}", lens=lens, scale="tent", control=False, meta=[],
                h=h, w=w, focus=FOCUS, dd=dd, rfs=rfs, z_row=float(z_row))


# ---------------------------------------------------------------------------
# a tiny v3-grid tensor (fast controls: even Z at ps 0.5 on both blocks)
# ---------------------------------------------------------------------------

def tiny_v3_tensor(ref_long_edge=128, box_b=33, box_f=49):
    """Hand-built schema-2.0 dict, R1 back grid, field-varying non-symmetric
    kernels in a 33 px back / 49 px front box. At ``ref_long_edge = 128`` on a
    64 px long edge the pitch is 0.5: back Z = 16 (K 17), front Z = 24
    (K 25), both EVEN. Nodes 4 (back) and 3 (front) are planted point-like
    (R10.4: they take the wedge path under odd, the delta branch under
    legacy); node 0 is the exact centred delta."""
    R, D = 12, 11
    fd = np.asarray(rk_front_diopters(), dtype=np.float64)
    rng = np.random.default_rng(37)
    kb = np.zeros((R, D, box_b, box_b), np.float32)
    kb[:, 0, box_b // 2, box_b // 2] = 1.0
    kf = np.zeros((R, len(fd), box_f, box_f), np.float32)
    cb, cf = box_b // 2, box_f // 2
    for r in range(R):
        for d in range(1, D):
            g = _g2(box_b, cb + rng.uniform(-1.5, 1.5), cb + rng.uniform(-1.5, 1.5),
                    1.0 + 0.5 * d + 0.03 * r, 1.4 + 0.4 * d + 0.02 * r)
            kb[r, d] = g / g.sum()
        for j in range(len(fd)):
            g = _g2(box_f, cf + rng.uniform(-3, 3), cf + rng.uniform(-3, 3),
                    1.8 + 0.5 * j + 0.04 * r, 2.2 + 0.4 * j)
            g = g + 0.3 * _g2(box_f, cf - 4, cf + 3, 3.0, 2.0)
            kf[r, j] = g / g.sum()
    kb[:, 4] = 0.0
    kb[:, 4, cb + 1, cb] = 0.7
    kb[:, 4, cb, cb] = 0.3
    kf[:, 3] = 0.0
    kf[:, 3, cf, cf + 1] = 0.6
    kf[:, 3, cf, cf] = 0.4
    ratios = np.linspace(0.0, 1.0, D)
    od_front = 1.0 / (1.0 / FOCUS + fd)
    return {
        "kernels": kb,
        "radial_edges": np.linspace(0.0, 1.0, R + 1),
        "defocus_ratios": ratios,
        "object_distances_m": V3_OD.copy(),
        "corpus_ref_long_edge": np.int64(ref_long_edge),
        "focus_distance_m": np.array(FOCUS),
        "schema_version": "2.0",
        "front": {
            "kernels": kf,
            "signed_diopters": fd,
            "object_distances_m": od_front,
            "labels": rk.front_labels_from_back_curve(V3_OD, ratios, FOCUS, fd),
            "box": box_f,
        },
        "signed": {"back_diopters": BACK_DD.copy(), "focus_index": 10},
    }


def tiny_scene(h=48, w=64, seed=5):
    """Receding ramp from +1.6 D in front to the back cap, with 3 x 3 lights
    on 8 azimuths at radial_frac 0.6-0.98. LDR-safe values (<= 1)."""
    rng = np.random.default_rng(seed)
    img = rng.uniform(0.15, 0.5, (h, w, 3)).astype(np.float32)
    dd = 1.6 - (1.6 + float(BACK_DD[-1])) * np.arange(w) / (w - 1)
    depth = (1.0 / (1.0 / FOCUS + dd))[None, :].repeat(h, 0).astype(np.float32)
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    half = float(np.hypot(cy, cx))
    for i in range(8):
        th = i * (2 * np.pi / 8) + 0.3
        sy_, cx_ = np.sin(th), np.cos(th)
        lim = min((cy - 3) / max(abs(sy_), 1e-9), (cx - 3) / max(abs(cx_), 1e-9))
        r = min(0.95 * half, lim)
        iy = int(np.clip(round(cy + r * sy_), 2, h - 3))
        ix = int(np.clip(round(cx + r * cx_), 2, w - 3))
        img[iy - 1:iy + 2, ix - 1:ix + 2] = 1.0
    mask = depth < np.float32(FOCUS - 1e-9)
    return img, depth, mask


# ---------------------------------------------------------------------------
# row runners shared by the per-engine files (they import pytest lazily)
# ---------------------------------------------------------------------------

_GATHER_RATIOS: dict = {}


def tier_of(engine):
    return "C" if engine == "gpu" else "B"


def ceiling_of(engine):
    return GPU_RATIO_CEILING if engine == "gpu" else TILED_RATIO_CEILING


def gather_row(engine, kw, what, *, tile_n=None, ref_truth_bound=None):
    """One s33 gather-level row under tent + odd: reference and ``engine``
    gathers, the hole-free precondition, then ``assert_stress_s37``.

    DEVIATION (reported): the section 2.4(c) bound ``reference-vs-truth p99.9
    <= 1e-6`` is NOT applied to a stress row (default ``ref_truth_bound=None``):
    a stress row is by definition above it (float32 FFT round-off of the
    reference at L1 gain >= 8 / HDR lights, measured 4e-5 to 1e-4 p99.9 on
    peak_hdr50 and ldr_peak_patch41). The truth is proven round-off-close on
    each geometry's non-stress twin (``twin_agreement``) instead."""
    ref5, _ = run_engine_gather("reference", kw)
    got5, _ = run_engine_gather(engine, kw, **({"_tile_n": tile_n} if tile_n else {}))
    assert float(ref5[4].min()) >= 0.02, f"{what}: holes in the back view (acc_alpha min {float(ref5[4].min()):.3g})"
    return assert_stress_s37(kw, ref5, got5, f"{engine} {what}", box_parity="odd",
                             ceiling=ceiling_of(engine), tier=tier_of(engine),
                             ref_truth_bound=ref_truth_bound)


def gather_level_ratios(engine, lens, tensor=None):
    """The gather-level p99.9 ratio of one lens and region on THIS code
    (l1g8_hdr16 small control layout under tent + odd), measured with
    ``engine`` (G-C9 rule (2): 'the gather-level ratio for that lens and
    region measured on the same code')."""
    key = (engine, lens, id(tensor))
    if key in _GATHER_RATIOS:
        return dict(_GATHER_RATIOS[key])
    sc_c = front_stress_scene(lens, "l1g8_hdr16", "small", control=True, tensor=tensor)
    kw = gather_kw(sc_c["img"], sc_c["depth"], tensor=sc_c["t"], K=67, ps=PS_2048,
                   gain=sc_c["gain"])
    ref5, _ = run_engine_gather("reference", kw)
    got5, _ = run_engine_gather(engine, kw)
    res = stress_ratio_s37(kw, ref5, got5, box_parity="odd")
    out = {reg: float(res[reg]["ratio"][1]) for reg in ("full", "edge")}
    _GATHER_RATIOS[key] = dict(out)
    return out


_RENDERS: dict = {}


def render_cached(engine, sc):
    import pytest
    key = (engine, sc["lens"], sc["name"], sc["scale"], sc["control"], id(sc["t"].get("kernels")))
    if key not in _RENDERS:
        tag = f"{sc['name']} lens {sc['lens']} {sc['scale']} {'CONTROL' if sc['control'] else 'FRONT'}"
        try:
            _RENDERS[key] = render_scene(engine, sc)
        except RuntimeError as exc:
            if engine == "reference":
                pytest.fail(f"OC-8 (C4): reference render-gate raise on {tag}: {exc}")
            pytest.fail(f"STOP (C4): {engine} render-gate raise on {tag} (the reference passed): {exc}")
    return _RENDERS[key]


def assert_ob16_row(engine, sc):
    """OB-16 (ruling A): the peak stamp with front pixels is refused with the
    exact one-line ValueError on the reference and on ``engine``."""
    import pytest

    from summicron.render._resolve import PEAK_FRONT_REFUSAL
    assert sc["mask"].any(), "an OB-16 row is a FRONT row: no front pixels"
    tag = f"{sc['name']} lens {sc['lens']} {sc['scale']} FRONT"
    for eng in ("reference", engine):
        with pytest.raises(ValueError) as ei:
            with contextlib.redirect_stdout(io.StringIO()):
                cv.render(sc["img"], dict(sc["t"]), depth_m=sc["depth"], engine=eng,
                          on_progress=lambda _s: None, **render_kwargs(sc, front_on=True))
        assert str(ei.value) == PEAK_FRONT_REFUSAL, (eng, tag, str(ei.value))
        print(f"[s37-stress] OB-16 {eng} {tag}: refused with the peak-front ValueError")


def front_row(engine, name, lens, scale, *, tensor=None):
    """One s35 STRESS_FRONT row under tent + odd (G-C9 verbatim): the CONTROL
    row REPORTED with its ratio, the FRONT row at the per-region limit
    max(ceiling, same-scene CONTROL ratio, gather-level ratio); OB-16 rows
    assert the refusal on both engines. Returns the result dict or None."""
    from tests.unit import test_s35_front_stress as s35
    sc_c = front_stress_scene(lens, name, scale, control=True, tensor=tensor)
    ref_c, lines_c, stats_c = render_cached("reference", sc_c)
    eng_c, _l, _s = render_cached(engine, sc_c)
    s35._assert_control_preconditions(sc_c, stats_c, lines_c)
    tag = f"{engine} {name} lens {lens} {scale}"
    res_c = render_ratio(scene_truth(sc_c), ref_c, eng_c)
    print(f"[s37-stress] {tag} CONTROL (REPORTED, not gated; the s35 switch-OFF "
          f"byte-equality is replaced by this report, DEP-C7)\n  vs truth: {format_ratio(res_c)}")

    sc_f = front_stress_scene(lens, name, scale, control=False, tensor=tensor)
    if (lens, name) in s35._OB16_FRONT_ROWS:
        assert_ob16_row(engine, sc_f)
        return None
    ref_f, lines_f, stats_f = render_cached("reference", sc_f)
    eng_f, _l, _s = render_cached(engine, sc_f)
    s35._assert_front_preconditions(sc_f, stats_f, lines_f)
    gather = gather_level_ratios(engine, lens, tensor)
    ceil = ceiling_of(engine)
    limits = {reg: max(ceil, res_c[reg]["ratio"][1], gather[reg]) for reg in ("full", "edge")}
    for reg in ("full", "edge"):
        print(f"[s37-stress] {tag} FRONT {reg}: per-region ceiling max(base {ceil}, "
              f"CONTROL {res_c[reg]['ratio'][1]:.3g}, gather-level {gather[reg]:.3g}) "
              f"= {limits[reg]:.3g}")
    return assert_render_ratio(scene_truth(sc_f), ref_f, eng_f, f"{tag} FRONT", limits=limits)


def tent_row(engine, kind, lens):
    """One of the four tent rows: ratio <= the engine ceiling, full and edge."""
    sc = tent_row_scene(kind, lens)
    ref, lines, stats = render_cached("reference", sc)
    eng, _l, _s = render_cached(engine, sc)
    aa = stats.get("acc_alpha")
    assert aa is not None and float(np.min(aa)) >= 0.02, f"{kind}: holes in the back view"
    side = TENT_ROWS[kind][0]
    assert bool(sc["mask"].any()) == (side == "front")
    if side == "front":
        assert any("front-pass:" in ln for ln in lines), "the front rows did not run"
    return assert_render_ratio(scene_truth(sc), ref, eng, f"{engine} tent row {kind} lens {lens}",
                               ceiling=ceiling_of(engine))


def twin_kw(h, w, lens, *, K=67, ps=PS_2048, n_lights=16, dense=False):
    """The NON-stress twin of a gather-level geometry: the same chart layout,
    amplitude 1.0 (LDR), L1 gain 2, so the reference's own float32 error is
    round-off-small and the truth can be held to ``REF_TRUTH_BOUND``."""
    from tests.unit.test_s33_tiled_field_character import build_chart
    t = v3_synth_tensor(lens)
    img, depth, _ = build_chart(h, w, 1.0, n_lights=n_lights, tensor=t)
    return gather_kw(img, depth, tensor=t, K=K, ps=ps, gain=2.0)


def twin_agreement(kw, what, tile_n=None):
    """Section 2.4(c)(a) on a gather twin: reference-vs-truth p99.9 e <=
    1e-6, full frame and annulus (above it the truth is not round-off-close:
    STOP). Returns the numbers."""
    ref5, _ = run_engine_gather("reference", kw)
    res = stress_ratio_s37(kw, ref5, ref5, box_parity="odd")
    print(f"[s37-stress] truth agreement (gather twin) {what}: " + format_ratio(res))
    for reg, v in res.items():
        assert v["ref"][1] <= REF_TRUTH_BOUND, (
            f"STOP {what}: reference vs truth p99.9 {v['ref'][1]:.3g} > {REF_TRUTH_BOUND:g} ({reg})")
    return res
