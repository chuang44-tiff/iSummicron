"""S33 Tier B: opt-in tiled overlap-save CPU engine for the layered gather.

``tiled_layered_gather`` takes the kwargs of ``convolve._layered_gather_diffuse``
(plus test-only ``threads`` and ``_tile_n``) and returns the same 5-tuple.
``convolve.render(engine="tiled")`` / ``--engine tiled`` call it (the switch is
``_resolve.resolve_engine``); the default path is the reference engine,
byte-identical. Tier B contract (see the tier spec): hard ceilings against the
reference on real scenes and charts at L1 gain <= 4; for the stress family, no
worse than 1.5x the reference's float32 error against a float64 truth (p99.9 meets
this everywhere measured; a few single-pixel maxima do not, see
``tests/unit/test_s33_tiled_stress_ratio.py``).

Design (locked-spec-S33-tiled.md section 2):

* Output tiles of side T = N - K + 1 partition the frame; each tile is one
  N x N circular convolution (overlap-save) per kernel on the reflect-padded
  image window, valid rows/cols [K-1, K-1+t).
* The same kernel bank as the reference (``_tile_schedule.slab_bank``).
* Weights on the fly from crops of the render's own maps; skips use the
  reference's global thresholds and exact-zero tile occupancy only.
* Bright-sparse (provisional, ruling R-B3): a tile whose input window holds no
  non-zero bright pixel has no bright inverse.
* One thread pool per gather call; every pixel is owned by exactly one tile job
  with a fixed operation order, so the output does not depend on the thread
  count or on completion order.
"""
from __future__ import annotations

import os
import warnings
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from types import SimpleNamespace

import numpy as np
import scipy.fft as sp_fft

from summicron.render import _tile_schedule as ts
from summicron.render import convolve as _cv

_CHUNK = 2                      # C: units per batched inverse FFT (small: bounds per-thread
                                # workspace; tiled peak RSS stays under the reference, R-B4)
_SPEC_BATCH = 16                # kernels per batched forward FFT


def _tile_spec(img, tile, K, N):
    """rfft2 of the tile's input window (copied to the origin of a zero
    N x N buffer), per channel: (C, N, N // 2 + 1) complex64."""
    py0, py1, px0, px1 = ts.input_window(tile, K)
    src = img[py0:py1, px0:px1]
    buf = np.zeros((img.shape[-1], N, N), dtype=np.float32)
    buf[:, : src.shape[0], : src.shape[1]] = np.moveaxis(src, -1, 0)
    return sp_fft.rfft2(buf, workers=1)


def _kernel_spectra(arrays, n, labels=None, workers=1):
    """Spectra of K x K kernels placed at the origin of zero N x N buffers.

    ``labels`` (d, ri, a | "delta", "diffuse" | "bright") is informational
    (the bank-identity test reads it). Returns (len(arrays), N, N // 2 + 1)
    complex64.
    """
    out = np.empty((len(arrays), n, n // 2 + 1), dtype=np.complex64)
    for i0 in range(0, len(arrays), _SPEC_BATCH):
        chunk = arrays[i0:i0 + _SPEC_BATCH]
        # SPEC AMENDMENT (user-ratified 2026-11-13, locked-spec-S33-tiled.md
        # section 12, amending 2.3): kernel spectra may be float64 transforms
        # stored as complex64. The image-side FFTs and the accumulation stay
        # float32 / complex64 (see _tile_spec).
        # float64 transform, rounded once to complex64: the kernel spectra are
        # reused by every tile, so their float32 round-off would be a systematic
        # error in each output (measured: lowers the stress-family error vs a
        # float64 truth to the reference's level or below).
        buf = np.zeros((len(chunk), n, n), dtype=np.float64)
        for j, k in enumerate(chunk):
            buf[j, : k.shape[0], : k.shape[1]] = k
        out[i0:i0 + len(chunk)] = sp_fft.rfft2(buf, workers=workers)  # -> complex64
    return out


def _convolve_chunk(spectra_img, spectra_ker, K, th, tw, N):
    """Batched inverse of ``S_img * K_spec`` (image spectrum first) for a chunk
    of units, cropped to the valid region: (C, 3, th, tw) float32 view."""
    c = len(spectra_ker)
    prod = np.empty((c, 3, N, N // 2 + 1), dtype=np.complex64)
    for j in range(c):
        np.multiply(spectra_img[j], spectra_ker[j][None], out=prod[j])
    full = sp_fft.irfft2(prod, s=(N, N), workers=1)
    return full[:, :, K - 1:K - 1 + th, K - 1:K - 1 + tw]


def tile_convolve_full(img_padded, kernel, H, W, *, N=None, threads=1):
    """Convolve the reflect-padded image with ONE kernel through the engine's
    tile primitives. Returns (H, W, 3) float32.

    Test helper for the geometric halo oracle: same window origin, FFT
    placement, product order and crop as the production job.
    """
    K = int(kernel.shape[0])
    N = ts.tile_n_for_ksize(K) if N is None else int(N)
    T, tiles = ts.plan_tiles(H, W, K, N)
    spec = _kernel_spectra([kernel], N)[0]
    out = np.zeros((H, W, 3), dtype=np.float32)

    def job(ti):
        tile = tiles[ti]
        y0, y1, x0, x1 = tile
        S = _tile_spec(img_padded, tile, K, N)
        conv = _convolve_chunk([S], [spec], K, y1 - y0, x1 - x0, N)[0]
        out[y0:y1, x0:x1] = np.moveaxis(conv, 0, -1)

    with ThreadPoolExecutor(max_workers=max(1, int(threads))) as ex:
        list(ex.map(job, range(len(tiles))))
    return out


def _update_best_donor(best_dist, best_d, best_b, d, sw_d, argmax_d_full,
                       out_d, out_b, huge):
    """The reference's streaming holes-fill update for one slab (verbatim
    arithmetic; strict ``<`` so the lowest d wins ties)."""
    validity_d = sw_d > _cv._EMPTY_SKIP_THRESH
    dist_d_for_this = np.abs(np.int32(d) - argmax_d_full).astype(np.int32)
    dist_masked_d = np.where(validity_d, dist_d_for_this, huge)
    better = dist_masked_d < best_dist
    if better.any():
        best_dist = np.where(better, dist_masked_d, best_dist)
        better_3 = better[..., None]
        best_d = np.where(better_3, out_d, best_d)
        best_b = np.where(better_3, out_b, best_b)
    return best_dist, best_d, best_b


def _halo_spec(src, N):
    """rfft2 of a (h, w, C) window copied to the origin of a zero N x N buffer:
    (C, N, N // 2 + 1) complex64 (the H-a masked spectra; same placement as
    ``_tile_spec``)."""
    buf = np.zeros((src.shape[-1], N, N), dtype=np.float32)
    buf[:, : src.shape[0], : src.shape[1]] = np.moveaxis(src, -1, 0)
    return sp_fft.rfft2(buf, workers=1)


def _convolve_chunk_n(spectra_img, spectra_ker, K, th, tw, N):
    """``_convolve_chunk`` for any channel count (the H-a masked job carries a
    4th, coverage channel)."""
    c = len(spectra_ker)
    ch = spectra_img[0].shape[0]
    prod = np.empty((c, ch, N, N // 2 + 1), dtype=np.complex64)
    for j in range(c):
        np.multiply(spectra_img[j], spectra_ker[j][None], out=prod[j])
    full = sp_fft.irfft2(prod, s=(N, N), workers=1)
    return full[:, :, K - 1:K - 1 + th, K - 1:K - 1 + tw]


def _tile_mask_window(ctx, tile, sw_tile):
    """The tile's H-a mask window ``M_d`` over its input window, or ``None``
    when the tile runs today's job (slab 0, or no mask effect: ``M == 1`` over
    the reach of the pixels that carry slab weight, or ``M == 0`` there, whose
    result is the unmasked fallback exactly)."""
    from summicron.render import _halo

    h = ctx.halo
    if h is None or ctx.d == 0:
        return None
    py0, py1, px0, px1 = ts.input_window(tile, ctx.K)
    Mw = _halo.mask_weights(h["dsrc_pad"][py0:py1, px0:px1], h["Dn"][ctx.d])
    rows = np.flatnonzero((sw_tile != 0).any(axis=1))
    cols = np.flatnonzero((sw_tile != 0).any(axis=0))
    Mr = Mw[rows[0]:rows[-1] + ctx.K, cols[0]:cols[-1] + ctx.K]
    if float(Mr.min()) >= 1.0 or float(Mr.max()) <= 0.0:
        return None
    return Mw


def _tile_unmasked_halo(ctx, tile, active, nd, has_b, win, wsafe):
    """The unmasked diffuse / bright result of the tile (the H-a fallback;
    computed only where it is read)."""
    K, N = ctx.K, ctx.N
    y0, y1, x0, x1 = tile
    th, tw = y1 - y0, x1 - x0
    S_d = _halo_spec(ctx.img_diffuse_padded[win], N) if nd else None
    S_b = _halo_spec(ctx.img_bright_padded[win], N) if (nd and has_b) else None
    S_f = _halo_spec(ctx.img_padded[win], N) if len(nd) != len(active) else None
    out = np.zeros((3, th, tw), dtype=np.float32)
    for i0 in range(0, len(active), _CHUNK):
        chunk = active[i0:i0 + _CHUNK]
        conv = _convolve_chunk_n(
            [S_f if u.a is None else S_d for u, _ in chunk],
            [u.spec for u, _ in chunk], K, th, tw, N)
        for j, (u, w) in enumerate(chunk):
            out += w * conv[j]
    out_b = None
    if has_b:
        out_b = np.zeros((3, th, tw), dtype=np.float32)
        for i0 in range(0, len(nd), _CHUNK):
            chunk = nd[i0:i0 + _CHUNK]
            conv = _convolve_chunk_n(
                [S_b] * len(chunk), [u.spec_bright for u, _ in chunk],
                K, th, tw, N)
            for j, (u, w) in enumerate(chunk):
                out_b += w * conv[j]
        out_b /= wsafe
    return out / wsafe, out_b


def _tile_job_halo(ctx, tile, sl, active, nd, has_b, wsum, sw_tile, Mw):
    """s40 H-a for one tile of one slab ``d >= 1`` (locked-spec-r9.md §1, the
    ``effmask2`` design): masked image spectra replace the unmasked ones (same
    count), the mask's own spectrum rides as a 4th (coverage) channel of the
    diffuse inverse batch, the bright channel is NOT renormalised, and the
    unmasked fallback is computed only where ``r < 1`` on a pixel that carries
    slab weight."""
    from summicron.render import _halo
    from summicron.render.api import CancelledError

    K, N = ctx.K, ctx.N
    y0, y1, x0, x1 = tile
    th, tw = y1 - y0, x1 - x0
    py0, py1, px0, px1 = ts.input_window(tile, K)
    win = (slice(py0, py1), slice(px0, px1))
    M3 = Mw[..., None]
    S_m = _halo_spec(M3, N)                       # the one extra 1-channel FFT
    S_d = (np.concatenate([_halo_spec(ctx.img_diffuse_padded[win] * M3, N), S_m])
           if nd else None)
    S_b = (_halo_spec(ctx.img_bright_padded[win] * M3, N)
           if (nd and has_b) else None)
    S_f = (np.concatenate([_halo_spec(ctx.img_padded[win] * M3, N), S_m])
           if len(nd) != len(active) else None)
    out = np.zeros((4, th, tw), dtype=np.float32)
    for i0 in range(0, len(active), _CHUNK):
        if ctx.cancel is not None and ctx.cancel.is_set():
            raise CancelledError(
                f"render cancelled inside slab {ctx.d} (tiled engine)")
        chunk = active[i0:i0 + _CHUNK]
        conv = _convolve_chunk_n(
            [S_f if u.a is None else S_d for u, _ in chunk],
            [u.spec for u, _ in chunk], K, th, tw, N)
        for j, (u, w) in enumerate(chunk):
            out += w * conv[j]
    out_b = None
    if has_b:
        out_b = np.zeros((3, th, tw), dtype=np.float32)
        for i0 in range(0, len(nd), _CHUNK):
            if ctx.cancel is not None and ctx.cancel.is_set():
                raise CancelledError(
                    f"render cancelled inside slab {ctx.d} (tiled engine)")
            chunk = nd[i0:i0 + _CHUNK]
            conv = _convolve_chunk_n(
                [S_b] * len(chunk), [u.spec_bright for u, _ in chunk],
                K, th, tw, N)
            for j, (u, w) in enumerate(chunk):
                out_b += w * conv[j]
    del S_d, S_b, S_f, S_m
    wsafe = np.maximum(wsum, 1e-8)
    out /= wsafe
    if has_b:
        out_b /= wsafe
    cov = out[3]
    r = _halo.coverage_ratio(cov)
    sc = (1.0 / np.maximum(cov, _halo.COV_FLOOR)).astype(np.float32)
    o = out[:3] * sc
    ob = out_b                                    # bright: not renormalised
    if bool(((r < 1.0) & (sw_tile != 0)).any()):
        u_o, u_ob = _tile_unmasked_halo(ctx, tile, active, nd, has_b, win, wsafe)
        o = r * o + (1.0 - r) * u_o
        if has_b:
            ob = r * ob + (1.0 - r) * u_ob
    mix = sw_tile.astype(np.float32)[..., None]
    o_cl = np.moveaxis(o.astype(np.float32, copy=False), 0, -1)
    ctx.output[sl] += o_cl * mix
    ob_cl = None
    if has_b:
        ob_cl = np.moveaxis(ob.astype(np.float32, copy=False), 0, -1)
        ctx.output_bright[sl] += ob_cl * mix
    if ctx.hole_d is not None:
        ctx.hole_d[sl] = o_cl
        if has_b:
            ctx.hole_b[sl] = ob_cl


def _tile_job(ctx, ti):
    """One output tile of one slab: weights, units, finishing. Writes only the
    tile's own disjoint slices."""
    from summicron.render.api import CancelledError

    if ctx.cancel is not None and ctx.cancel.is_set():
        raise CancelledError(
            f"render cancelled inside slab {ctx.d} (tiled engine)"
        )
    st = ctx.stats
    tile = ctx.tiles[ti]
    y0, y1, x0, x1 = tile
    th, tw = y1 - y0, x1 - x0
    sl = (slice(y0, y1), slice(x0, x1))
    K, N = ctx.K, ctx.N
    sw_tile = ctx.sw_d[sl]
    tile_has_sw = bool((sw_tile != 0).any())

    basis, wt = ts.tile_weights(ctx.radial_frac_map, ctx.wedge_idx, ctx.r_centers, tile)
    wsum = np.zeros((th, tw), dtype=np.float32)
    dwsum = np.zeros((th, tw), dtype=np.float32)
    active = []                      # (unit, w) of tile-active bank units
    hats = {} if wt.dtype.kind == "f" else None     # s44: one hat per wedge
    for u in ctx.units:
        if u.a is None:
            if not st.bpos[ti, u.ri]:
                continue
            w = basis[u.ri].astype(np.float32)
            wsum += w
            dwsum += w
        else:
            if not st.wpos[ti, u.ri, u.a]:
                continue
            w = ts.wedge_weight(basis[u.ri], wt, u.a, hats)
            wsum += w
        if u.bank and tile_has_sw:
            active.append((u, w))

    ctx.weight_sum[sl] += wsum
    ctx.delta_weight_sum[sl] += dwsum
    if not active:
        return

    has_b = bool(st.has_bright[ti])
    nd = [x for x in active if x[0].a is not None]
    if ctx.halo is not None and ctx.d >= 1:
        # s40 H-a: a tile whose mask window has no effect runs today's job below.
        Mw = _tile_mask_window(ctx, tile, sw_tile)
        if Mw is not None:
            _tile_job_halo(ctx, tile, sl, active, nd, has_b, wsum, sw_tile, Mw)
            return
    C, Cb = ctx.output.shape[2], ctx.output_bright.shape[2]     # s42: any channel count
    conv_d = _convolve_chunk if C == 3 else _convolve_chunk_n
    conv_b = _convolve_chunk if Cb == 3 else _convolve_chunk_n
    out = np.zeros((C, th, tw), dtype=np.float32)
    out_b = np.zeros((Cb, th, tw), dtype=np.float32) if has_b else None
    S_d = _tile_spec(ctx.img_diffuse_padded, tile, K, N) if nd else None
    S_b = _tile_spec(ctx.img_bright_padded, tile, K, N) if (nd and has_b) else None
    S_f = (
        _tile_spec(ctx.img_padded, tile, K, N)
        if len(nd) != len(active) else None
    )

    for i0 in range(0, len(active), _CHUNK):
        if ctx.cancel is not None and ctx.cancel.is_set():
            raise CancelledError(
                f"render cancelled inside slab {ctx.d} (tiled engine)"
            )
        chunk = active[i0:i0 + _CHUNK]
        conv = conv_d(
            [S_f if u.a is None else S_d for u, _ in chunk],
            [u.spec for u, _ in chunk], K, th, tw, N,
        )
        for j, (u, w) in enumerate(chunk):
            out += w * conv[j]
    if has_b:
        nd_chunks = [x for x in active if x[0].a is not None]
        for i0 in range(0, len(nd_chunks), _CHUNK):
            if ctx.cancel is not None and ctx.cancel.is_set():
                raise CancelledError(
                    f"render cancelled inside slab {ctx.d} (tiled engine)"
                )
            chunk = nd_chunks[i0:i0 + _CHUNK]
            conv = conv_b(
                [S_b] * len(chunk), [u.spec_bright for u, _ in chunk],
                K, th, tw, N,
            )
            for j, (u, w) in enumerate(chunk):
                out_b += w * conv[j]

    wsafe = np.maximum(wsum, 1e-8)
    out /= wsafe
    if has_b:
        out_b /= wsafe
    alpha = sw_tile.astype(np.float32)
    mix = alpha[..., None]
    out_cl = np.moveaxis(out, 0, -1)
    ctx.output[sl] += out_cl * mix
    if has_b:
        out_b_cl = np.moveaxis(out_b, 0, -1)
        ctx.output_bright[sl] += out_b_cl * mix
    if ctx.hole_d is not None:
        ctx.hole_d[sl] = out_cl
        if has_b:
            ctx.hole_b[sl] = out_b_cl


def tiled_layered_gather(
    *,
    depth_m, slab_w, img_lin,
    img_padded, img_diffuse_padded, img_bright_padded,
    kernels, defocus_ratios, radial_frac_map, r_centers, wedge_idx,
    kH, kW, pad, pix_scale, scaled_ksize, H, W,
    fft_state=None, slab_batch_size=None, on_progress=None, cancel=None,
    emit_log=True,
    bright_stamp_gain=None,
    active_slab_cap=None,
    slab_support_skip=True,
    basis_hoist=True,
    threads=None,
    _tile_n=None,
    _skip_holes=False,
    box_parity="legacy",
    bank_node=None,
    src_mask=None,
    exact_empty_skip=False,
):
    """Tiled overlap-save counterpart of ``convolve._layered_gather_diffuse``.

    Same kwargs (``fft_state``, ``slab_support_skip`` and ``basis_hoist`` are
    accepted and ignored) and the same return
    ``(output, output_bright, weight_sum, delta_weight_sum, acc_alpha)``.
    ``threads`` and ``_tile_n`` are test-only.

    s42: ``img_lin`` / the padded images may carry any number of channels
    (the edge layers pass colour + opacity); the bright pair may have its own
    count. ``src_mask`` needs exactly 3. ``exact_empty_skip`` skips a slab only
    when its weights are all exactly zero (default: today's threshold).

    s40 H-a (``back_halo``, locked-spec-r9.md §1): ``src_mask`` is ``None``
    (today's code path, byte-identical) or the tensor's ``object_distances_m``
    (an array, or a dict with key ``"od"``); every slab ``d >= 1`` then blurs
    only the sources behind ``M_d`` (see ``_tile_job_halo``).
    """
    # s37 C2: validate (same messages as ``ts.slab_bank``); the keywords reach
    # ``slab_bank`` only under odd (legacy call list unchanged).
    if not isinstance(box_parity, str) or box_parity not in ("legacy", "odd"):
        raise ValueError("box_parity must be 'legacy' or 'odd'")
    if bank_node is not None and (
        isinstance(bank_node, bool)
        or not isinstance(bank_node, (int, np.integer)) or bank_node < 0
    ):
        raise ValueError("bank_node must be None or a non-negative int")
    _bp_kw = ({"box_parity": box_parity, "bank_node": bank_node}
              if box_parity != "legacy" else {})
    from summicron.render.api import CancelledError

    K = int(scaled_ksize)
    N = ts.tile_n_for_ksize(K) if _tile_n is None else int(_tile_n)
    if _tile_n is not None and N < K + 1:
        raise ValueError(f"_tile_n={N} must be >= K+1 (K={K})")
    if int(pad) != K // 2:
        raise ValueError(
            f"engine 'tiled' is not available for pad={pad} with kernel size "
            f"{K} (expected pad == K // 2); use --engine reference"
        )
    D_gate = slab_w.shape[0]
    nr = int(len(r_centers))
    C, Cb = img_lin.shape[2], img_bright_padded.shape[2]
    if src_mask is not None and (C != 3 or Cb != 3):
        raise ValueError("src_mask needs 3-channel images")

    if slab_batch_size is None:
        batch_size = _cv._SLAB_BATCH_SIZE
    else:
        batch_size = int(slab_batch_size)
    if batch_size < 1:
        raise ValueError(f"slab_batch_size must be >= 1, got {batch_size!r}")
    effective_cap = (
        max(_cv._MAX_ACTIVE_SLABS, D_gate // 2) if active_slab_cap is None
        else int(active_slab_cap)
    )
    n_batches = (D_gate + batch_size - 1) // batch_size
    if batch_size * n_batches > max(effective_cap * 4, D_gate * 4):
        raise ValueError(
            f"slab_batch_size * n_batches = {batch_size * n_batches} "
            f"exceeds hard upper bound on (D_gate={D_gate}, "
            f"effective_cap={effective_cap}); pick smaller "
            f"--slab-batch-size."
        )

    if cancel is not None and cancel.is_set():
        raise CancelledError(f"render cancelled at slab 0/{D_gate}")

    P = max(1, int(threads)) if threads is not None else min(8, os.cpu_count() or 1)

    halo = None
    if src_mask is not None and not _skip_holes:
        from summicron.render import _halo

        od_h = np.asarray(
            src_mask["od"] if isinstance(src_mask, dict) else src_mask,
            dtype=np.float64)
        if od_h.shape != (D_gate,):
            raise ValueError(
                f"src_mask: object distances {od_h.shape} != D = {D_gate}")
        with np.errstate(divide="ignore", invalid="ignore"):
            dsrc = 1.0 / od_h[0] - 1.0 / np.asarray(depth_m, np.float64)
        # padded exactly like the image (reflect, same pad), float32
        halo = {"dsrc_pad": np.pad(dsrc, int(pad), mode="reflect").astype(np.float32),
                "Dn": _halo.slab_depths_diopters(od_h)}
        del dsrc

    output = np.zeros_like(img_lin)
    output_bright = np.zeros((H, W, Cb), dtype=img_lin.dtype)
    weight_sum = np.zeros((H, W), dtype=np.float32)
    delta_weight_sum = np.zeros((H, W), dtype=np.float32)
    acc_alpha = np.zeros((H, W), dtype=np.float32)

    T, tiles = ts.plan_tiles(H, W, K, N)
    nt = len(tiles)
    holes_predicted = ts.predict_holes(slab_w, _cv._EMPTY_SKIP_THRESH)
    if _skip_holes:
        # C7b: the front calls zero every pixel outside their read region
        # themselves (the holes donors would be discarded), so the donor /
        # hole buffers (~14 planes at native) are never built. Inside the
        # region acc_alpha == 1.0, so no pixel there is ever a hole.
        holes_predicted = False

    argmax_d_full = HUGE = best_dist = best_d = best_b = None
    hole_d = hole_b = None
    if holes_predicted:
        argmax_d_full = np.argmax(slab_w, axis=0).astype(np.int32)
        HUGE = np.int32(D_gate * 10)
        best_dist = np.full((H, W), HUGE, dtype=np.int32)
        best_d = np.zeros((H, W, C), dtype=np.float32)
        best_b = np.zeros((H, W, Cb), dtype=np.float32)

    active_count = 0
    _warned_cap = False
    ex = ThreadPoolExecutor(max_workers=P)
    try:
        rows = list(ex.map(
            lambda ti: ts.tile_stats_row(
                radial_frac_map, wedge_idx, r_centers, tiles[ti],
                img_bright_padded, K),
            range(nt),
        ))
        stats = ts.assemble_stats(rows)
        del rows
        any_bright = bool(stats.has_bright.any())

        ctx = SimpleNamespace(
            K=K, N=N, tiles=tiles, stats=stats,
            radial_frac_map=radial_frac_map, wedge_idx=wedge_idx,
            r_centers=r_centers, cancel=cancel,
            img_padded=img_padded, img_diffuse_padded=img_diffuse_padded,
            img_bright_padded=img_bright_padded,
            output=output, output_bright=output_bright,
            weight_sum=weight_sum, delta_weight_sum=delta_weight_sum,
            d=0, sw_d=None, units=None, hole_d=None, hole_b=None,
            halo=halo,
        )

        for d in range(D_gate):
            if cancel is not None and cancel.is_set():
                raise CancelledError(f"render cancelled at slab {d}/{D_gate}")
            if on_progress is not None:
                on_progress(f"  Slab {d + 1}/{D_gate}")
            sw_d = slab_w[d]
            if (not sw_d.any() if exact_empty_skip
                    else float(sw_d.max()) < _cv._EMPTY_SKIP_THRESH):
                continue
            active_count += 1
            if active_count > effective_cap and not _warned_cap:
                warnings.warn(
                    f"layered_gather: exceeded _MAX_ACTIVE_SLABS={effective_cap} "
                    f"(D={D_gate}, active_count={active_count}); continuing — "
                    f"possible pathological depth spread.",
                    RuntimeWarning,
                    stacklevel=2,
                )
                _warned_cap = True

            # Bank-support flags (full-frame OR of per-tile joint support).
            joint = list(ex.map(
                lambda ti: ts.joint_support_row(
                    stats, ti, sw_d[tiles[ti][0]:tiles[ti][1],
                                    tiles[ti][2]:tiles[ti][3]],
                    radial_frac_map, wedge_idx, r_centers, tiles[ti]),
                range(nt),
            ))
            bank_flags = np.logical_or.reduce(joint, axis=0)
            del joint
            units = ts.slab_bank(
                d, nr=nr, kernels=kernels, defocus_ratios=defocus_ratios,
                kH=kH, kW=kW, pix_scale=pix_scale, scaled_ksize=scaled_ksize,
                bright_stamp_gain=bright_stamp_gain,
                gmax_ri=stats.gmax_ri, gmax_ria=stats.gmax_ria,
                bank_flags=bank_flags,
                **_bp_kw,
                # s44: blended wedges mean many more kernels; rotate on the threads
                **({"stamp": any_bright, "pool": ex}
                   if wedge_idx.dtype.kind == "f" else {}),
            )
            bank = [u for u in units if u.bank]
            if bank:
                arrays, labels, owners = [], [], []
                for u in bank:
                    if u.a is None:
                        arrays.append(u.kernel)
                        labels.append((d, u.ri, "delta", "diffuse"))
                        owners.append((u, "spec"))
                    else:
                        arrays.append(u.kernel)
                        labels.append((d, u.ri, u.a, "diffuse"))
                        owners.append((u, "spec"))
                        if any_bright:
                            arrays.append(u.kernel_bright)
                            labels.append((d, u.ri, u.a, "bright"))
                            owners.append((u, "spec_bright"))
                specs = _kernel_spectra(arrays, N, labels, workers=P)
                for (u, attr), s in zip(owners, specs):
                    setattr(u, attr, s)
                del specs, arrays
                # The spectra own the data; free the spatial kernels.
                for u in bank:
                    u.kernel = u.kernel_bright = None

            if holes_predicted:
                hole_d = np.zeros((H, W, C), dtype=np.float32)
                hole_b = np.zeros((H, W, Cb), dtype=np.float32)
            ctx.d, ctx.sw_d, ctx.units = d, sw_d, units
            ctx.hole_d, ctx.hole_b = hole_d, hole_b
            job = partial(_tile_job, ctx)
            for _ in ex.map(job, range(nt)):
                pass

            acc_alpha += sw_d.astype(np.float32)

            if holes_predicted:
                best_dist, best_d, best_b = _update_best_donor(
                    best_dist, best_d, best_b, d, sw_d, argmax_d_full,
                    hole_d, hole_b, HUGE,
                )
                hole_d = hole_b = None
            ctx.units = None
            del units, bank
    finally:
        ex.shutdown(wait=True, cancel_futures=True)

    if emit_log:
        _cv._emit(
            on_progress,
            f"  layered_gather: active_slabs={active_count}/{D_gate}, "
            f"acc_alpha mean={float(acc_alpha.mean()):.3f}, "
            f"holes={int((acc_alpha < 0.02).sum())} pixels"
        )

    if _skip_holes:
        return output, output_bright, weight_sum, delta_weight_sum, acc_alpha

    holes = acc_alpha < 0.02
    if holes.any():
        if not holes_predicted:
            raise RuntimeError(
                "tiled engine: hole prediction disagrees with the accumulated "
                "alpha (internal error)"
            )
        has_valid = best_dist < HUGE
        fallback = img_lin
        valid_and_holes = (holes & has_valid)[..., None]
        output = np.where(valid_and_holes, best_d, output)
        output_bright = np.where(valid_and_holes, best_b, output_bright)
        noone_and_holes = (holes & ~has_valid)[..., None]
        output = np.where(noone_and_holes, fallback, output)
        output_bright = np.where(noone_and_holes, 0.0, output_bright)
        acc_alpha = np.where(holes & has_valid, np.float32(1.0), acc_alpha)
        acc_alpha = np.where(holes & ~has_valid, np.float32(1.0), acc_alpha)

    return output, output_bright, weight_sum, delta_weight_sum, acc_alpha


# ---------------------------------------------------------------------------
# s35 Tier C, package C2 (locked-spec-s35-engines.md §2.1 Route A): the tiled
# front call. Everything below is an addition. Inside the 0.5.2 function
# ``tiled_layered_gather`` the only edit is the C7b ``_skip_holes`` keyword and
# its two holes-skip branches (departure DC-17, ACCEPTED BY USER 2026-12-01);
# the 0.5.2 gather and every per-tile helper above are otherwise REUSED
# UNCHANGED here.
# This function reaches the front convolution through ``tiled_layered_gather``
# alone and calls no reference convolution entry point (fact 5: never
# ``_apply_kernel``, ``_scatter_one_slab_fixed_d_basis``,
# ``_layered_gather_diffuse``, ``_build_image_fft_state``,
# ``_fftconvolve_hoisted``, ``_irfft2_rows`` or ``_kernel_rfft2_staged``).
# ---------------------------------------------------------------------------

def tiled_front_call(
    *,
    kf_all, j, kind,
    img_diffuse_pad, img_bright_pad, img_full_pad,
    region,
    radial_frac_map, r_centers, wedge_idx,
    front_scaled, front_pad, pix_scale, H, W,
    bright_stamp_gain=None,
    cancel=None,
    threads=None,
    _tile_n=None,
    box_parity="legacy",
):
    """One front call of the tiled engine (Route A, locked-spec-s35-engines.md
    §2.1): the UNCHANGED 0.5.2 :func:`tiled_layered_gather` driven with a
    ONE-ROW indicator weight stack and the kernel slice ``kf_all[:, j:j+1]``.

    ``kind`` is a test-spy label only — one of ``"colour"``, ``"coverage"``,
    ``"inpaint_colour"``, ``"inpaint_coverage"``; the arithmetic is identical
    for all four (the gather's own bank labels stay
    ``(0, ri, a | "delta", "diffuse" | "bright")``).

    Route A facts (spec §0, facts 3-5):

    * ``slab_w`` is the read-region indicator (float32 1.0 inside ``region``,
      0.0 outside), shape ``(1, H, W)``: inside the region the gather's
      ``out * sw_tile`` multiply is by exactly 1.0, so the tile output equals
      the reference's ``Σ w_ang·conv / max(Σ w_ang, 1e-8)`` up to FFT
      round-off. The joint-support flags ``(w_ang > 0) & (sw != 0)`` then
      cannot clip spill (fact 3); the exact V2c output-side skip comes free
      (fact 5, §2.2). No per-tile threshold, never a slab weight other than
      the indicator (§2.2 forbidden list).
    * ``kf_all[:, j:j+1]`` is a VIEW, never a copy of a different row and
      never a mirrored/flipped/reused back kernel: slab index 0 carries no
      special meaning (fact 4) — ``_build_basis_kernel`` with ``use_idx=True``
      reads ``kernels[ri, 0] == kf_all[ri, j]``, and the S2 delta / is_delta
      branches are keyed on content under legacy and on the NODE index
      under ``box_parity='odd'`` (s37 C2: this call passes ``bank_node=j``,
      since the one-node view always shows d = 0), so row 0 (``_make_delta(Hf)``) still
      maps to the exact ``_make_delta(front_scaled)`` delta unit.
    * Front geometry only: ``K = front_scaled``, ``pad = front_pad``, its own
      N from ``tile_n_for_ksize`` and its own tile plan — never the back
      pass's K/pf/pb/pad or tile plan (fact 6, §2.3).
    * Outside the read region the gather's holes path writes a donor or
      ``img_lin`` (fact 5): the returned CONVOLVED arrays are ZEROED there
      (``np.where(region, x, 0)``, by branch, never the holes donor or
      ``img_lin``) before returning, as §2.1 requires. ``weight_sum`` is the
      gather's closed-form sum, ZEROED outside the read region like the
      convolved arrays (``np.where(region, weight_sum, 0)``, CF FIX-3; the
      §2.3 pair byte-equality gate compares the two calls of one pair, same
      region and same unit set).

    Returns ``(D, Bt, W_j)``: the diffuse result and the separate bright-stamp
    result of the one gather, each already ``max(wsum, 1e-8)``-divided by the
    gather itself (the executor must NOT divide again), and the closed-form
    ``weight_sum`` for the §2.3 checks. ``threads`` / ``_tile_n`` are the
    gather's test-only hooks, passed through.
    """
    region = np.asarray(region, dtype=bool)
    slab_w = region.astype(np.float32)[None]            # (1, H, W) indicator
    kernels = kf_all[:, j:j + 1]                        # VIEW, row j at index 0
    Hf = int(kf_all.shape[-1])
    img_lin = img_full_pad[front_pad:front_pad + H, front_pad:front_pad + W]
    _bp = ({"box_parity": box_parity, "bank_node": int(j)}
           if box_parity != "legacy" else {})
    output, output_bright, weight_sum, _delta_weight_sum, _acc_alpha = (
        tiled_layered_gather(
            depth_m=np.zeros((H, W), dtype=np.float32),
            slab_w=slab_w,
            img_lin=img_lin,
            img_padded=img_full_pad,
            img_diffuse_padded=img_diffuse_pad,
            img_bright_padded=img_bright_pad,
            kernels=kernels,
            defocus_ratios=np.zeros(1),
            radial_frac_map=radial_frac_map,
            r_centers=r_centers,
            wedge_idx=wedge_idx,
            kH=Hf, kW=Hf,
            pad=front_pad,
            pix_scale=pix_scale,
            scaled_ksize=front_scaled,
            H=H, W=W,
            fft_state=None,
            slab_batch_size=None,
            on_progress=None,
            cancel=cancel,
            emit_log=False,
            bright_stamp_gain=bright_stamp_gain,
            active_slab_cap=None,
            threads=threads,
            _tile_n=_tile_n,
            _skip_holes=True,
            **_bp,
        )
    )
    # Zero outside the read region (§2.1; never the holes-path donor or
    # img_lin). Inside, the ×1.0 indicator multiply is exact (fact 3).
    # C7b: the ``np.where`` result is already float32, so ``astype`` does
    # not copy it a second time; the gather outputs die as soon as zeroed.
    D = np.where(region[..., None], output, 0).astype(np.float32, copy=False)
    del output
    Bt = np.where(region[..., None], output_bright, 0).astype(
        np.float32, copy=False)
    del output_bright
    # CF FIX-3: zeroed outside the read region like the gpu executor (§2.1).
    return D, Bt, np.where(region, weight_sum, 0).astype(np.float32, copy=False)
