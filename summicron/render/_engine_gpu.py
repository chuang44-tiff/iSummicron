"""S33 Tier C: opt-in MLX (Apple GPU) engine for the layered gather.

``gpu_layered_gather`` takes the kwargs of ``convolve._layered_gather_diffuse``
(plus test-only ``threads``, ``_tile_n``, ``_pairs``, ``_tile_chunk``,
``_host_acc``, ``_cache_limit``) and returns the same 5-tuple. It is the Tier B
tiled schedule with the executor moved to the GPU:

* Every decision (tile plan, statistics, joint support, kernel bank, skips,
  holes, donors) is made on the CPU by ``_tile_schedule`` / ``_engine_tiled``,
  imported and not copied. MLX only executes: image spectra, products, inverse
  FFTs, weighted accumulation, the closed-form weight sums and the epilogue.
* The SAME kernel bank: the same K x K float32 kernels from the same bank
  units. Their spectra are float32 transforms computed ON the GPU
  (``_gpu_kernel_spectra``, one ``mx.fft.rfft2`` over the zero-padded stack;
  user ruling 2026-11-14, precision per engine: gpu float32, tiled float64).
  ``_engine_tiled._kernel_spectra`` (CPU float64) is not used by this engine.
* FFT sides are 324 or 512 (``_tile_schedule.tile_n_for_ksize``), never more.
* ``mlx`` is imported only inside functions: the package imports and renders
  without it.
* Batch and chunk sizes are fixed functions of N (MLX ``irfft2`` is not
  batch-invariant, so the output is deterministic per configuration).
* Accumulation is scatter-free (a take-based dense add): one IEEE float32 add
  per pixel, in the reference unit order.

Spec: doc/plan/phase2/section33_speed-052/locked-spec-S33-gpu.md.
"""
from __future__ import annotations

import contextvars
import os
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import numpy as np

from summicron.render import _engine_tiled as et
from summicron.render import _tile_schedule as ts
from summicron.render import convolve as _cv

# C7b: set only by ``gpu_front_call`` around its gather — the front calls zero
# every pixel outside their read region themselves, so the gather's holes
# donors (~14 full planes at native) are never built for them. A ContextVar
# (not a signature change) avoids a signature edit; the holes-skip lines
# themselves WERE added inside the 0.5.2 gather ``_gather_body`` (two
# ``_SKIP_HOLES.get()`` branches; departure DC-17, ACCEPTED BY USER
# 2026-12-01). The body runs in the caller's thread, so the value is always visible.
_SKIP_HOLES = contextvars.ContextVar("_gpu_skip_holes", default=False)

# Fixed batching constants, a pure function of N (spec 2.4). Provisional cache
# limits (spec 2.6, ruling R-C2).
_PAIRS_SMALL, _CHUNK_SMALL, _HOST_ACC_SMALL, _CACHE_SMALL = 64, 16, False, 1 << 30
_PAIRS_LARGE, _CHUNK_LARGE, _HOST_ACC_LARGE, _CACHE_LARGE = 16, 8, True, 1 << 29

_LAST_RUN: dict = {}        # execution record (tests / probe only; no production reader)
_TIMES: dict = {}           # INDICATIVE per-stage wall split of the last gather
_PROFILE_SPLIT = False      # tests/probes only: evaluate contributions before the add

_WS_BLOCK = 64              # tiles per block of the weight-sum graphs
_STAT_BLOCK = 8             # tiles per block of the planning maxima

# s40 H-a constants, imported from ``_halo`` (numpy / scipy only) so they cannot drift.
from summicron.render._halo import COV_FLOOR as _HALO_FLOOR  # noqa: E402
from summicron.render._halo import COV_RAMP_LO as _HALO_RAMP_LO  # noqa: E402
from summicron.render._halo import COV_RAMP_WIDTH as _HALO_RAMP_W  # noqa: E402

# User ruling 2026-11-14: gpu kernel spectra are float32 transforms computed on
# the GPU. The constant exists so the contract is one greppable switch; False
# is not supported by the shipped engine (it would reintroduce the CPU float64
# path the ruling retired).
_GPU_F32_SPECTRA = True

# Cache-limit guard (audit r1 bug 2): overlapping gathers must restore the
# caller's MLX cache limit exactly once, by the last one out.
_CACHE_LOCK = threading.Lock()
_CACHE_DEPTH = 0
_CACHE_PREV = None


def _gpu_kernel_spectra(arrays, n, labels=None):
    """Spectra of K x K float32 kernels placed at the origin of zero N x N
    buffers: one ``mx.fft.rfft2`` over the stack, on the GPU stream. Returns an
    evaluated ``mx.array`` (len(arrays), N, N // 2 + 1) complex64.

    ``labels`` (d, ri, a | "delta", "diffuse" | "bright") is informational (the
    bank-identity tests read it). The kernels are transformed unchanged: no
    rotation, crop, clip, flip or renormalisation here."""
    import mlx.core as mx

    assert _GPU_F32_SPECTRA
    buf = np.zeros((len(arrays), n, n), dtype=np.float32)
    for j, k in enumerate(arrays):
        buf[j, : k.shape[0], : k.shape[1]] = k
    with mx.stream(mx.gpu):
        spec = mx.fft.rfft2(mx.array(buf))
        mx.eval(spec)
    return spec


def _config_for(n: int):
    if n <= 324:
        return _PAIRS_SMALL, _CHUNK_SMALL, _HOST_ACC_SMALL, _CACHE_SMALL
    return _PAIRS_LARGE, _CHUNK_LARGE, _HOST_ACC_LARGE, _CACHE_LARGE


def availability():
    """None when the engine is usable, else the reason it is not."""
    try:
        import mlx.core as mx
    except ImportError:
        return "mlx is not importable"
    try:
        if not mx.metal.is_available():
            return "no Metal GPU device"
    except Exception:
        return "no Metal GPU device"
    return None


def _retag(msg: str) -> str:
    return msg.replace("engine 'tiled'", "engine 'gpu'")


def _t(key, t0):
    _TIMES[key] = _TIMES.get(key, 0.0) + (time.perf_counter() - t0)


# --------------------------------------------------------------------------
# tile layout (host)
# --------------------------------------------------------------------------

def to_tiles(a, ny, nx, T):
    """(H, W[, C]) -> (nt, [C,] T, T), zero padded, row-major tiles."""
    H, W = a.shape[:2]
    if a.ndim == 2:
        p = np.zeros((ny * T, nx * T), a.dtype)
        p[:H, :W] = a
        return np.ascontiguousarray(
            p.reshape(ny, T, nx, T).transpose(0, 2, 1, 3).reshape(ny * nx, T, T))
    C = a.shape[2]
    p = np.zeros((ny * T, nx * T, C), a.dtype)
    p[:H, :W] = a
    return np.ascontiguousarray(
        p.reshape(ny, T, nx, T, C).transpose(0, 2, 4, 1, 3).reshape(ny * nx, C, T, T))


def from_tiles(t, ny, nx, T, H, W, ex=None):
    """(nt, [C,] T, T) -> (H, W[, C]), one tile at a time (one copy of the frame);
    with ``ex`` the tiles, which are disjoint, are copied on its threads."""
    out = np.empty((H, W, *t.shape[1:-2]), t.dtype)

    def one(i):
        y, x = i // nx * T, i % nx * T
        part = out[y:y + T, x:x + T]
        a = t[i] if t.ndim == 3 else t[i].transpose(1, 2, 0)
        part[...] = a[:part.shape[0], :part.shape[1]]

    list((ex.map if ex is not None else map)(one, range(ny * nx)))
    return out


def _compact_basis(radial_frac_map, r_centers, tiles, *, wedge_idx=None, T=None, ex=None):
    """Compact weight planes in tile layout.

    Returns ``(ri_lo uint8, w_lo f32, w_hi f32, wedge uint8 | None)``, each
    ``(nt, T, T)`` (``wedge`` is None when ``wedge_idx`` is not given).
    The planes come from ``ts._tile_compact`` (the schedule's compact form of
    ``convolve._radial_basis_weights``, checked plane for plane against it), so no
    second weight formula exists. At most two basis planes are non-zero per pixel
    (``ri_lo`` and ``ri_lo + 1``).
    """
    rc = np.asarray(r_centers, dtype=np.float32)
    nr = int(rc.shape[0])
    if nr < 2:
        raise ValueError(
            "engine 'gpu' is not available for fewer than 2 radial bins; "
            "use --engine reference"
        )
    nt = len(tiles)
    if T is None:
        T = max(max(t[1] - t[0], t[3] - t[2]) for t in tiles)
    blend = wedge_idx is not None and wedge_idx.dtype.kind == "f"     # s44
    wi = wedge_idx if wedge_idx is not None else np.zeros(np.shape(radial_frac_map), np.uint8)
    o_ri = np.zeros((nt, T, T), np.uint8)
    o_lo = np.zeros((nt, T, T), np.float32)
    o_hi = np.zeros((nt, T, T), np.float32)
    o_wd = np.zeros((nt, T, T), np.float32 if blend else np.uint8)

    def one(ti):
        y0, y1, x0, x1 = tiles[ti]
        th, tw = y1 - y0, x1 - x0
        ri_lo, lo, hi = ts._tile_compact(radial_frac_map[y0:y1, x0:x1], rc)
        o_ri[ti, :th, :tw] = ri_lo
        o_lo[ti, :th, :tw] = lo
        o_hi[ti, :th, :tw] = hi
        o_wd[ti, :th, :tw] = wi[y0:y1, x0:x1]

    if ex is None:
        for ti in range(nt):
            one(ti)
    else:
        for _ in ex.map(one, range(nt)):
            pass
    return o_ri, o_lo, o_hi, (o_wd if wedge_idx is not None else None)


# s43: planning statistics on the GPU, from the uploaded compact planes. The
# basis is >= 0, so a max over a (bin, wedge) set also tells whether any of it
# is positive; maxima and flags are exact.

def _gpu_wedge_max(mx, g, tids, nr, *, nz=None, per_tile=False):
    """Max of ``basis[ri]`` over each wedge of the tiles ``tids`` (numpy ids),
    shaped (radial bins, wedges), or one row per tile with ``per_tile``. ``nz`` limits
    the pixels to a tile-layout bool mask. Scatter-free: a few neighbouring
    tiles span few bins and wedges, so each present pair is one reduction."""
    out = np.zeros((len(tids), nr, _cv.N_ANG), np.float32)
    for b0 in range(0, len(tids), _STAT_BLOCK):
        ids = mx.array(np.asarray(tids[b0:b0 + _STAT_BLOCK], np.int32))
        ri = mx.take(g.rilo, ids, axis=0).astype(mx.int32)
        wd = mx.take(g.wedge, ids, axis=0).astype(mx.int32)
        lo, hi = mx.take(g.wlo, ids, axis=0), mx.take(g.whi, ids, axis=0)
        if nz is not None:
            m = mx.take(nz, ids, axis=0)
            lo, hi = mx.where(m, lo, 0), mx.where(m, hi, 0)
        r0, r1 = int(mx.min(ri).item()), int(mx.max(ri).item()) + 1      # +1: the upper plane
        a0, a1 = int(mx.min(wd).item()), int(mx.max(wd).item())
        rows = []
        for r in range(r0, r1 + 1):
            plane = mx.where(ri == r, lo, mx.where(ri == r - 1, hi, 0))
            rows.append(mx.stack([mx.max(mx.where(wd == a, plane, 0), axis=(1, 2))
                                  for a in range(a0, a1 + 1)], axis=1))
        out[b0:b0 + _STAT_BLOCK, r0:r1 + 1, a0:a1 + 1] = np.array(mx.stack(rows, axis=1))
    return out if per_tile else out.max(axis=0, initial=0)


def _gpu_tiles(mx, a, ny, nx, T):
    """``to_tiles`` of a 2-D plane, on the GPU."""
    H, W = a.shape
    p = mx.pad(mx.array(a), ((0, ny * T - H), (0, nx * T - W)))
    return p.reshape(ny, T, nx, T).transpose(0, 2, 1, 3).reshape(ny * nx, T, T)


def _build_take_src(local_tiles, c, count):
    """Source index vector for one rank's take-based add.

    ``local_tiles[i]`` is the chunk-local tile of the i-th contribution row of
    this rank. Returns an int32 vector of length ``c``: the contribution row for
    each tile, or ``count`` (the appended all-zero row) for a tile with no pair
    in this rank. A tile (hence a row) referenced twice is a hard error.
    """
    local_tiles = np.asarray(local_tiles, dtype=np.int64)
    if len(np.unique(local_tiles)) != len(local_tiles):
        raise RuntimeError(
            "gpu engine: duplicate tile in one accumulation rank (internal error)"
        )
    src = np.full(int(c), int(count), dtype=np.int32)
    src[local_tiles] = np.arange(len(local_tiles), dtype=np.int32)
    return src


def _angle_weight(mx, u, a):
    """``cv._angle_weight`` of a float wedge map, on the GPU (same float32 expression)."""
    d = mx.abs(u - a.astype(mx.float32))
    d = mx.minimum(d, float(_cv.N_ANG_BLEND) - d)
    return mx.maximum(1.0 - d, 0.0)


def _pair_weights(rilo, wlo, whi, wedge, tid, ri, a):
    """Per-pair weight planes ``(P, T, T)``, bit-equal to ``ts.wedge_weight``.

    ``a < 0`` is the is_delta unit (weight = basis[ri]). ``rilo``/``wlo``/``whi``/
    ``wedge`` are the uploaded compact planes (mx arrays, tile layout); ``tid``,
    ``ri``, ``a`` are int32 mx vectors.
    """
    import mlx.core as mx

    rl = mx.take(rilo, tid, axis=0).astype(mx.int32)
    wl = mx.take(wlo, tid, axis=0)
    wh = mx.take(whi, tid, axis=0)
    blend = wedge.dtype == mx.float32                   # s44: angular positions
    wd = mx.take(wedge, tid, axis=0)
    if not blend:
        wd = wd.astype(mx.int32)
    rr = ri[:, None, None]
    aa = a[:, None, None]
    zero = mx.zeros((1, 1, 1), mx.float32)
    one = mx.ones((1, 1, 1), mx.float32)
    b = mx.where(rl == rr, wl, mx.where(rl + 1 == rr, wh, zero))
    m = _angle_weight(mx, wd, aa) if blend else (wd == aa).astype(mx.float32)
    m = mx.where(aa < 0, one, m)
    return b * m


def _windows(g, img, tids):
    """(n, 3, N, N) float32 windows of ``img`` for output tiles ``tids`` (GPU).

    One contiguous row band is uploaded; each window is copied to the origin of
    a zero N x N buffer (overlap-save).
    """
    import mlx.core as mx

    wins = [ts.input_window(g.tiles[ti], g.K) for ti in tids]
    r0 = min(w[0] for w in wins)
    r1 = max(w[1] for w in wins)
    band = mx.array(np.ascontiguousarray(img[r0:r1]))
    out = []
    for (py0, py1, px0, px1) in wins:
        src = band[py0 - r0:min(py1, r1) - r0, px0:px1].transpose(2, 0, 1)
        hh, ww = src.shape[1], src.shape[2]
        if hh != g.N or ww != g.N:
            src = mx.pad(src, ((0, 0), (0, g.N - hh), (0, g.N - ww)))
        out.append(src)
    return mx.stack(out)


def _windows_masked(g, img, tids, mwin, with_cov):
    """``_windows`` times the per-tile source-mask windows (GPU multiply); with
    ``with_cov`` the mask itself is appended as a 4th channel (the coverage)."""
    import mlx.core as mx

    w = _windows(g, img, tids)
    ms = np.zeros((len(tids), 1, g.N, g.N), np.float32)
    for j, ti in enumerate(tids):
        m = mwin[ti]
        ms[j, 0, :m.shape[0], :m.shape[1]] = m
    M = mx.array(ms)
    w = w * M
    return mx.concatenate([w, M], axis=1) if with_cov else w


def _check_cancel(g, d):
    if g.cancel is not None and g.cancel.is_set():
        from summicron.render.api import CancelledError

        raise CancelledError(f"render cancelled inside slab {d} (gpu engine)")


def _run_waves(g, cols, acc, kspec, S, d):
    """Execute the pairs of one chunk in waves and accumulate rank by rank.

    ``cols`` = (loc, tid, sr, kr, ri, a, rank) int32 vectors sorted by
    (rank, tid); ``acc`` is the chunk accumulator ``(c, 3, T, T)``. After every
    wave the result is evaluated (no graph outlives a wave).
    """
    import mlx.core as mx

    loc, tid, sr, kr, ri, aa, rank = cols
    n = len(loc)
    T, N, K = g.T, g.N, g.K
    c = acc.shape[0]
    zero_row = mx.zeros((1, acc.shape[1], T, T), mx.float32)
    for w0 in range(0, n, g.pairs):
        _check_cancel(g, d)
        sl = slice(w0, min(n, w0 + g.pairs))
        t0 = time.perf_counter()
        prod = mx.take(S, mx.array(sr[sl]), axis=0) * mx.take(
            kspec, mx.array(kr[sl]), axis=0)[:, None]
        full = mx.fft.irfft2(prod, s=(N, N))
        w = _pair_weights(g.rilo, g.wlo, g.whi, g.wedge,
                          mx.array(tid[sl]), mx.array(ri[sl]), mx.array(aa[sl]))
        contrib = full[:, :, K - 1:K - 1 + T, K - 1:K - 1 + T] * w[:, None]
        if _PROFILE_SPLIT:
            mx.eval(contrib)
            _t("waves_conv", t0)
            t0 = time.perf_counter()
        r_w = rank[sl]
        loc_w = loc[sl]
        for r in np.unique(r_w):
            sel = np.nonzero(r_w == r)[0]
            s0, s1 = int(sel[0]), int(sel[-1]) + 1
            if s1 - s0 != len(sel):
                raise RuntimeError("gpu engine: rank rows not contiguous (internal error)")
            src = _build_take_src(loc_w[s0:s1], c, s1 - s0)
            blk = mx.concatenate([contrib[s0:s1], zero_row])
            acc = acc + mx.take(blk, mx.array(src), axis=0)
        mx.eval(acc)
        _t("waves_add" if _PROFILE_SPLIT else "waves", t0)
        g.n_waves += 1
    return acc


def _chunk_columns(units, chunk, dpairs, bpairs, srow, kidx_d, kidx_b, is_b):
    """Pair table of one chunk as int32 columns
    ``(loc, tid, sr, kr, ri, a, rank)`` sorted by (rank, tid), or None.

    ``rank`` is the pair's index in its tile's reference unit order (bright
    pairs: in the bright sub-sequence, which is what the reference adds)."""
    rec = []
    for j, ti in enumerate(chunk):
        lst = bpairs[ti] if is_b else dpairs[ti]
        for rank, ui in enumerate(lst):
            u = units[ui]
            kind = "b" if is_b else ("f" if u.a is None else "d")
            rec.append((
                j, ti, srow[(kind, ti)],
                (kidx_b if is_b else kidx_d)[ui], u.ri,
                -1 if u.a is None else u.a, rank))
    if not rec:
        return None
    arr = np.array(rec, dtype=np.int32)
    arr = arr[np.lexsort((arr[:, 1], arr[:, 6]))]
    return tuple(np.ascontiguousarray(arr[:, k]) for k in range(7))


def gpu_tile_convolve_full(img_padded, kernel, H, W, *, N=None):
    """Convolve the reflect-padded image with ONE kernel through the engine's
    GPU primitives. Returns (H, W, 3) float32. Test helper for the halo oracle:
    same window origin, FFT placement, product order and crop as production."""
    import mlx.core as mx

    K = int(kernel.shape[0])
    N = ts.tile_n_for_ksize(K) if N is None else int(N)
    T, tiles = ts.plan_tiles(H, W, K, N)
    spec = _gpu_kernel_spectra([kernel], N)[0]
    out = np.zeros((H, W, 3), dtype=np.float32)
    g = SimpleNamespace(tiles=tiles, K=K, N=N)
    with mx.stream(mx.gpu):
        for ti, (y0, y1, x0, x1) in enumerate(tiles):
            S = mx.fft.rfft2(_windows(g, img_padded, [ti]))
            full = mx.fft.irfft2(S * spec[None, None], s=(N, N))
            crop = full[0, :, K - 1:K - 1 + (y1 - y0), K - 1:K - 1 + (x1 - x0)]
            mx.eval(crop)
            out[y0:y1, x0:x1] = np.moveaxis(np.array(crop), 0, -1)
    return out


def gpu_layered_gather(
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
    _pairs=None,
    _tile_chunk=None,
    _host_acc=None,
    _cache_limit=None,
    box_parity="legacy",
    _bank_node=None,
    src_mask=None,
):
    """MLX counterpart of ``convolve._layered_gather_diffuse``.

    s42: ``img_lin`` / the padded images may carry any number of channels (the
    edge layers pass colour + opacity); the bright pair may have its own count.
    ``src_mask`` needs exactly 3.

    s40 H-a (``back_halo``, locked-spec-r9.md §1, item 10): ``src_mask`` is
    ``None`` (today's code path, byte-identical) or the tensor's
    ``object_distances_m`` (array, or dict with key ``"od"``); see
    ``_gather_body`` for the masked tile pass.

    Same kwargs (``fft_state``, ``slab_support_skip`` and ``basis_hoist`` are
    accepted and ignored) and the same return
    ``(output, output_bright, weight_sum, delta_weight_sum, acc_alpha)``.
    The underscore keywords are test-only.
    """
    # s37 C3: ``box_parity`` / ``_bank_node`` are validated here (same messages
    # as ``ts.slab_bank``) and reach ``slab_bank`` ONLY under odd; under
    # legacy every call list is the 0.5.3 one. The node keyword carries a
    # leading underscore (a front-call-only hook, like ``_tile_n``) because
    # the unedited E6 signature test requires every non-reference extra
    # parameter of this gather to be ``threads`` or underscore-prefixed.
    if not isinstance(box_parity, str) or box_parity not in ("legacy", "odd"):
        raise ValueError("box_parity must be 'legacy' or 'odd'")
    if _bank_node is not None and (
        isinstance(_bank_node, bool)
        or not isinstance(_bank_node, (int, np.integer)) or _bank_node < 0
    ):
        raise ValueError("bank_node must be None or a non-negative int")
    from summicron.render.api import CancelledError

    K = int(scaled_ksize)
    try:
        N = ts.tile_n_for_ksize(K) if _tile_n is None else int(_tile_n)
    except ValueError as e:
        raise ValueError(_retag(str(e))) from None
    if _tile_n is not None and N < K + 1:
        raise ValueError(f"_tile_n={N} must be >= K+1 (K={K})")
    if int(pad) != K // 2:
        raise ValueError(
            f"engine 'gpu' is not available for pad={pad} with kernel size "
            f"{K} (expected pad == K // 2); use --engine reference"
        )
    nr = int(len(r_centers))
    if nr < 2:
        raise ValueError(
            "engine 'gpu' is not available for fewer than 2 radial bins; "
            "use --engine reference"
        )
    D_gate = slab_w.shape[0]
    if src_mask is not None and (img_lin.shape[2] != 3 or img_bright_padded.shape[2] != 3):
        raise ValueError("src_mask needs 3-channel images")

    # s40 H-a: padded source offsets (same reflect pad as the image) and the
    # per-slab D_d; nothing is built when src_mask is None.
    halo = None
    if src_mask is not None:
        from summicron.render import _halo

        od_h = np.asarray(
            src_mask["od"] if isinstance(src_mask, dict) else src_mask,
            dtype=np.float64,
        )
        if od_h.shape != (D_gate,):
            raise ValueError(
                f"src_mask: object distances {od_h.shape} != D = {D_gate}"
            )
        with np.errstate(divide="ignore", invalid="ignore"):
            dsrc = 1.0 / od_h[0] - 1.0 / np.asarray(depth_m, np.float64)
        halo = (np.pad(dsrc, int(pad), mode="reflect").astype(np.float32),
                _halo.slab_depths_diopters(od_h))
        del dsrc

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

    import mlx.core as mx

    pairs, chunk_n, host_acc, cache_limit = _config_for(N)
    if _pairs is not None:
        pairs = int(_pairs)
    if _tile_chunk is not None:
        chunk_n = int(_tile_chunk)
    if _host_acc is not None:
        host_acc = bool(_host_acc)
    if _cache_limit is not None:
        cache_limit = int(_cache_limit)

    P = max(1, int(threads)) if threads is not None else min(8, os.cpu_count() or 1)

    _TIMES.clear()
    t_all = time.perf_counter()
    global _CACHE_DEPTH, _CACHE_PREV
    with _CACHE_LOCK:
        if _CACHE_DEPTH == 0:
            _CACHE_PREV = mx.set_cache_limit(cache_limit)
        _CACHE_DEPTH += 1
    ex = ThreadPoolExecutor(max_workers=P)
    try:
        entry_active = mx.get_active_memory()
        mx.reset_peak_memory()
        with mx.stream(mx.gpu):
            res, n_waves = _gather_body(
                mx, ex, P, K=K, N=N, nr=nr, D_gate=D_gate,
                pairs=pairs, chunk_n=chunk_n, host_acc=host_acc,
                effective_cap=effective_cap,
                depth_m=depth_m, slab_w=slab_w, img_lin=img_lin,
                img_padded=img_padded, img_diffuse_padded=img_diffuse_padded,
                img_bright_padded=img_bright_padded,
                kernels=kernels, defocus_ratios=defocus_ratios,
                radial_frac_map=radial_frac_map, r_centers=r_centers,
                wedge_idx=wedge_idx, kH=kH, kW=kW, pix_scale=pix_scale,
                scaled_ksize=scaled_ksize, H=H, W=W, on_progress=on_progress,
                cancel=cancel, emit_log=emit_log,
                bright_stamp_gain=bright_stamp_gain,
                **({} if box_parity == "legacy" else
                   {"box_parity": box_parity, "bank_node": _bank_node}),
                **({} if halo is None else {"halo": halo}),
            )
        _LAST_RUN.clear()
        _LAST_RUN.update({
            "device": "gpu", "waves": n_waves,
            "peak_bytes": int(mx.get_peak_memory()),
            "cache_limit": int(cache_limit),
            "entry_active_bytes": int(entry_active),
        })
    finally:
        ex.shutdown(wait=True, cancel_futures=True)
        with _CACHE_LOCK:
            _CACHE_DEPTH -= 1
            if _CACHE_DEPTH == 0:
                mx.set_cache_limit(_CACHE_PREV)
                mx.clear_cache()
    _TIMES["gather_total"] = time.perf_counter() - t_all
    return res


def _gather_body(mx, ex, P, *, K, N, nr, D_gate, pairs, chunk_n, host_acc,
                 effective_cap, depth_m, slab_w, img_lin, img_padded,
                 img_diffuse_padded, img_bright_padded, kernels, defocus_ratios,
                 radial_frac_map, r_centers, wedge_idx, kH, kW, pix_scale,
                 scaled_ksize, H, W, on_progress, cancel, emit_log,
                 bright_stamp_gain, box_parity="legacy", bank_node=None,
                 halo=None):
    """The gather proper. Returns ``(5-tuple, n_waves)``; every MLX array is
    local to this call, so it is released when it returns."""
    from summicron.render.api import CancelledError

    blend = wedge_idx.dtype.kind == "f"                     # s44: 64 blended wedges
    NA = _cv.N_ANG_BLEND if blend else _cv.N_ANG
    C, Cb = img_lin.shape[2], img_bright_padded.shape[2]     # s42: any channel count
    if halo is not None:
        from summicron.render import _halo
    T, tiles = ts.plan_tiles(H, W, K, N)
    nt = len(tiles)
    ny, nx = (H + T - 1) // T, (W + T - 1) // T
    if ny * nx != nt:
        raise RuntimeError("gpu engine: tile grid mismatch (internal error)")
    # C7b: front and layer calls never read donors
    holes_predicted = (not _SKIP_HOLES.get()
                       and ts.predict_holes(slab_w, _cv._EMPTY_SKIP_THRESH))

    argmax_d_full = HUGE = best_dist = best_d = best_b = None
    if holes_predicted:
        argmax_d_full = np.argmax(slab_w, axis=0).astype(np.int32)
        HUGE = np.int32(D_gate * 10)
        best_dist = np.full((H, W), HUGE, dtype=np.int32)
        best_d = np.zeros((H, W, C), dtype=np.float32)
        best_b = np.zeros((H, W, Cb), dtype=np.float32)

    # ---- per-render CPU planning -----------------------------------------
    t0 = time.perf_counter()
    h_ri, h_lo, h_hi, h_wd = _compact_basis(
        radial_frac_map, r_centers, tiles, wedge_idx=wedge_idx, T=T, ex=ex)
    if h_wd.max() > NA if blend else int(h_wd.max()) >= NA:
        raise RuntimeError("gpu engine: wedge id out of range (internal error)")
    g = SimpleNamespace(
        K=K, N=N, T=T, tiles=tiles, cancel=cancel, pairs=pairs, n_waves=0,
        rilo=mx.array(h_ri), wlo=mx.array(h_lo), whi=mx.array(h_hi),
        wedge=mx.array(h_wd),
    )
    del h_ri, h_lo, h_hi, h_wd
    mx.eval(g.rilo, g.wlo, g.whi, g.wedge)
    _t("plan_upload", t0)

    one_value = not any(img_bright_padded.strides)      # a broadcast constant (the layers' zeros)

    def has_bright(tile):
        if one_value:
            return bool(img_bright_padded.flat[0] != 0)
        py0, py1, px0, px1 = ts.input_window(tile, K)
        return bool(np.count_nonzero(img_bright_padded[py0:py1, px0:px1]) > 0)

    t0 = time.perf_counter()
    if blend:
        # s44: a pixel is in two wedges and a tile spans dozens, so the
        # schedule's sort-based statistics (CPU threads) beat GPU reductions
        stats = ts.assemble_stats(list(ex.map(
            lambda tile: ts.tile_stats_row(
                radial_frac_map, wedge_idx, r_centers, tile, img_bright_padded, K),
            tiles)))
    else:
        wmax = _gpu_wedge_max(mx, g, range(nt), nr, per_tile=True)
        wpos = wmax > 0
        stats = ts.TileStats(
            bmax=wmax.max(axis=2), bpos=wpos.any(axis=2), wmax=wmax, wpos=wpos,
            has_bright=np.array(list(ex.map(has_bright, tiles)), dtype=bool))
    any_bright = bool(stats.has_bright.any())
    _t("plan_stats", t0)

    t0 = time.perf_counter()
    if host_acc:
        h_output = np.zeros((nt, C, T, T), np.float32)
        h_output_b = np.zeros((nt, Cb, T, T), np.float32)
        g_output = g_output_b = None
    else:
        g_output = mx.zeros((nt, C, T, T), mx.float32)
        g_output_b = mx.zeros((nt, Cb, T, T), mx.float32)
    g_wsum_tot = mx.zeros((nt, T, T), mx.float32)
    g_dwsum_tot = mx.zeros((nt, T, T), mx.float32)
    mx.eval(g_wsum_tot, g_dwsum_tot,
            *( [g_output, g_output_b] if not host_acc else []))
    _t("plan_upload", t0)

    acc_alpha = np.zeros((H, W), dtype=np.float32)
    active_count = 0
    warned_cap = False
    zero_out = mx.zeros((1, C, T, T), mx.float32)
    zero_out_b = mx.zeros((1, Cb, T, T), mx.float32)
    wkey = g_wsum = g_dw = None
    tile_px = np.array([(y1 - y0) * (x1 - x0) for y0, y1, x0, x1 in tiles])

    for d in range(D_gate):
        if cancel is not None and cancel.is_set():
            raise CancelledError(f"render cancelled at slab {d}/{D_gate}")
        if on_progress is not None:
            on_progress(f"  Slab {d + 1}/{D_gate}")
        sw_d = slab_w[d]
        if float(sw_d.max()) < _cv._EMPTY_SKIP_THRESH:
            continue
        active_count += 1
        if active_count > effective_cap and not warned_cap:
            warnings.warn(
                f"layered_gather: exceeded _MAX_ACTIVE_SLABS={effective_cap} "
                f"(D={D_gate}, active_count={active_count}); continuing — "
                f"possible pathological depth spread.",
                RuntimeWarning,
                stacklevel=2,
            )
            warned_cap = True

        t0 = time.perf_counter()
        g_sw = _gpu_tiles(mx, sw_d.astype(np.float32), ny, nx, T)
        nz = g_sw != 0
        count = np.array(mx.sum(nz, axis=(1, 2)))
        tile_has_sw = count > 0
        # Bank-support flags (full-frame OR of the per-tile joint support). A
        # tile with weight everywhere has the support the statistics already hold.
        full = count == tile_px
        if blend:
            bank_flags = np.logical_or.reduce(list(ex.map(
                lambda ti: ts.joint_support_row(
                    stats, ti, sw_d[tiles[ti][0]:tiles[ti][1], tiles[ti][2]:tiles[ti][3]],
                    radial_frac_map, wedge_idx, r_centers, tiles[ti]),
                range(nt))), axis=0)
        else:
            wp = _gpu_wedge_max(mx, g, np.flatnonzero(tile_has_sw & ~full), nr, nz=nz) > 0
            wp |= stats.wpos[full].any(axis=0)
            bank_flags = np.concatenate([wp, wp.any(axis=1, keepdims=True)], axis=1)
        nz = None
        _t("plan_slab", t0)
        t0 = time.perf_counter()
        try:
            units = ts.slab_bank(
                d, nr=nr, kernels=kernels, defocus_ratios=defocus_ratios,
                kH=kH, kW=kW, pix_scale=pix_scale, scaled_ksize=scaled_ksize,
                bright_stamp_gain=bright_stamp_gain,
                gmax_ri=stats.gmax_ri, gmax_ria=stats.gmax_ria,
                bank_flags=bank_flags,
                **({} if box_parity == "legacy" else
                   {"box_parity": box_parity, "bank_node": bank_node}),
                **({"stamp": any_bright, "pool": ex} if blend else {}),
            )
        except ValueError as e:
            raise ValueError(_retag(str(e))) from None
        _t("bank_build", t0)

        # Kernel spectra: float32 transforms computed on the GPU (ruling 2026-11-14).
        t0 = time.perf_counter()
        bank = [u for u in units if u.bank]
        kidx_d, kidx_b = {}, {}
        g_kspec = None
        if bank:
            arrays, labels = [], []
            for ui, u in enumerate(units):
                if not u.bank:
                    continue
                if u.a is None:
                    kidx_d[ui] = len(arrays)
                    arrays.append(u.kernel)
                    labels.append((d, u.ri, "delta", "diffuse"))
                else:
                    kidx_d[ui] = len(arrays)
                    arrays.append(u.kernel)
                    labels.append((d, u.ri, u.a, "diffuse"))
                    if any_bright:
                        kidx_b[ui] = len(arrays)
                        arrays.append(u.kernel_bright)
                        labels.append((d, u.ri, u.a, "bright"))
            g_kspec = _gpu_kernel_spectra(arrays, N, labels)
            _t("kernel_spectra", t0)
            t0 = time.perf_counter()
            del arrays
            for u in bank:
                u.kernel = u.kernel_bright = None
        _t("spectra_upload", t0)

        # Per-slab weight sums, closed form of the reference's sequential sum.
        t0 = time.perf_counter()
        L = np.zeros((nr, NA), np.float32)
        Ld = np.zeros((nr, NA), np.float32)
        for u in units:
            if u.a is None:
                L[u.ri, :] = 1.0
                Ld[u.ri, :] = 1.0
            else:
                L[u.ri, u.a] = 1.0
        if (L.tobytes(), Ld.tobytes()) != wkey:
            wkey = (L.tobytes(), Ld.tobytes())
            g_wsum = g_dw = None
            gL = mx.array(L.reshape(-1))
            gLd = mx.array(Ld.reshape(-1))
            wblocks, dblocks = [], []
            for b0 in range(0, nt, _WS_BLOCK):
                b1 = min(nt, b0 + _WS_BLOCK)
                f0 = (g.rilo[b0:b1].astype(mx.int32) * NA
                      + g.wedge[b0:b1].astype(mx.int32))
                wl, wh = g.wlo[b0:b1], g.whi[b0:b1]
                if blend:
                    # the pixel's two wedges, each with its angular weight
                    u = g.wedge[b0:b1]
                    base = g.rilo[b0:b1].astype(mx.int32) * NA
                    a_lo = mx.floor(u).astype(mx.int32)
                    wb = db = 0
                    for a in (a_lo % NA, (a_lo + 1) % NA):
                        hat = _angle_weight(mx, u, a)
                        fa = base + a
                        wb = wb + hat * (wl * gL[fa] + wh * gL[fa + NA])
                        db = db + hat * (wl * gLd[fa] + wh * gLd[fa + NA])
                else:
                    wb = wl * gL[f0] + wh * gL[f0 + NA]
                    db = wl * gLd[f0] + wh * gLd[f0 + NA]
                mx.eval(wb, db)
                wblocks.append(wb)
                dblocks.append(db)
            g_wsum = mx.concatenate(wblocks) if len(wblocks) > 1 else wblocks[0]
            g_dw = mx.concatenate(dblocks) if len(dblocks) > 1 else dblocks[0]
            mx.eval(g_wsum, g_dw)
            del wblocks, dblocks, gL, gLd
        g_wsum_tot = g_wsum_tot + g_wsum
        g_dwsum_tot = g_dwsum_tot + g_dw
        mx.eval(g_wsum_tot, g_dwsum_tot, g_sw)
        _t("gpu_wsum", t0)

        # Per-tile pair lists, in the reference unit order (rank = list index).
        t0 = time.perf_counter()
        dpairs, bpairs, act_tiles = {}, {}, []
        for ti in range(nt):
            if not tile_has_sw[ti]:
                continue
            dl, bl = [], []
            for ui, u in enumerate(units):
                if not u.bank:
                    continue
                if u.a is None:
                    if not stats.bpos[ti, u.ri]:
                        continue
                elif not stats.wpos[ti, u.ri, u.a]:
                    continue
                dl.append(ui)
                if u.a is not None and stats.has_bright[ti]:
                    bl.append(ui)
            if dl:
                dpairs[ti], bpairs[ti] = dl, bl
                act_tiles.append(ti)
        _t("plan_pairs", t0)

        if holes_predicted:
            hole_t = np.zeros((nt, C, T, T), np.float32)
            hole_bt = np.zeros((nt, Cb, T, T), np.float32)

        def _halo_window(ti):
            """The tile's source-mask window, or None when today's job applies
            (identity mask over the reach of the pixels that carry slab weight,
            or an all-zero one whose result is the unmasked fallback exactly)."""
            tile = tiles[ti]
            y0, y1, x0, x1 = tile
            py0, py1, px0, px1 = ts.input_window(tile, K)
            mw = _halo.mask_weights(halo[0][py0:py1, px0:px1], halo[1][d])
            swt = sw_d[y0:y1, x0:x1] != 0
            rws = np.flatnonzero(swt.any(1))
            cls = np.flatnonzero(swt.any(0))
            mr = mw[rws[0]:rws[-1] + K, cls[0]:cls[-1] + K]
            if mr.min() >= 1.0 or mr.max() <= 0.0:
                return None
            return mw

        def _compute(chunk, mwin):
            """One tile subset: ``(o, ob, cov)`` mx arrays, already divided by the
            closed-form weight sum. ``mwin`` is None (today's job) or a dict
            tile -> source-mask window (s40 H-a: masked image spectra plus a
            coverage channel on the diffuse stack; the bright stack is masked
            and NOT renormalised); ``cov`` is then the (c, T, T) masked coverage."""
            c = len(chunk)
            masked = mwin is not None
            t0 = time.perf_counter()
            need_d = [ti for ti in chunk
                      if any(units[ui].a is not None for ui in dpairs[ti])]
            need_f = [ti for ti in chunk
                      if any(units[ui].a is None for ui in dpairs[ti])]
            need_b = [ti for ti in chunk if bpairs[ti]]
            srow, stacks, stacks3, base = {}, [], [], 0
            for kind, img, need in (("d", img_diffuse_padded, need_d),
                                    ("f", img_padded, need_f),
                                    ("b", img_bright_padded, need_b)):
                if not need:
                    continue
                # masked: d/f carry the coverage as a 4th channel (4-ch stack),
                # the bright stack stays 3-ch and is NOT renormalised.
                # s42: a bright stack of another channel count is its own too.
                w3 = kind == "b" and (masked or Cb != C)
                win = (_windows_masked(g, img, need, mwin, kind != "b") if masked
                       else _windows(g, img, need))
                (stacks3 if w3 else stacks).append(win)
                for j, ti in enumerate(need):
                    srow[(kind, ti)] = (0 if w3 else base) + j
                if not w3:
                    base += len(need)
            _t("windows", t0)
            t0 = time.perf_counter()
            S = mx.fft.rfft2(mx.concatenate(stacks) if len(stacks) > 1 else stacks[0]) \
                if stacks else None
            if (masked or Cb != C) and need_b:
                S3 = mx.fft.rfft2(stacks3[0])
                mx.eval(S3)
            else:
                S3 = S
            if S is not None:
                mx.eval(S)
            _t("tile_spec", t0)

            acc_d = mx.zeros((c, 4 if masked else C, T, T), mx.float32)
            acc_b = mx.zeros((c, Cb, T, T), mx.float32)
            cd = _chunk_columns(units, chunk, dpairs, bpairs, srow, kidx_d, kidx_b, False)
            cb = _chunk_columns(units, chunk, dpairs, bpairs, srow, kidx_d, kidx_b, True)
            if cd is not None:
                acc_d = _run_waves(g, cd, acc_d, g_kspec, S, d)
            if cb is not None:
                acc_b = _run_waves(g, cb, acc_b, g_kspec, S3, d)

            cids = mx.array(np.array(chunk, dtype=np.int32))
            wsafe = mx.maximum(mx.take(g_wsum, cids, axis=0), 1e-8)[:, None]
            o = acc_d / wsafe
            ob = (acc_b / wsafe) if cb is not None else None
            if not masked:
                return o, ob, None
            return o[:, :3], ob, o[:, 3]

        def _combine(chunk, o3, ob, cov):
            """H-a: coverage division and the unmasked fallback (only where read)."""
            c = len(chunk)
            cids = mx.array(np.array(chunk, dtype=np.int32))
            r = mx.minimum(mx.maximum((cov - _HALO_RAMP_LO) / _HALO_RAMP_W, 0.0), 1.0)  # (no clip: the field-adversarial AST gate)
            o = o3 * (1.0 / mx.maximum(cov, _HALO_FLOOR))[:, None]
            sw_c = mx.take(g_sw, cids, axis=0)
            need = (r < 1.0) & (sw_c != 0)
            fb = np.nonzero(np.array(mx.any(need, axis=(1, 2))))[0]
            if len(fb):
                fbt = [chunk[i] for i in fb]
                u_o, u_ob, _ = _compute(fbt, None)
                src = np.full(c, len(fbt), dtype=np.int32)
                src[fb] = np.arange(len(fbt), dtype=np.int32)
                s_fb = mx.array(src)
                zero1 = mx.zeros((1, 3, T, T), mx.float32)
                u_o_f = mx.take(mx.concatenate([u_o, zero1]), s_fb, axis=0)
                r3 = r[:, None]
                o = r3 * o + (1.0 - r3) * u_o_f
                if u_ob is not None:
                    u_ob_f = mx.take(mx.concatenate([u_ob, zero1]), s_fb, axis=0)
                    ob = (r3 * ob + (1.0 - r3) * u_ob_f) if ob is not None else \
                        (1.0 - r3) * u_ob_f
                elif ob is not None:
                    ob = r3 * ob
            return o, ob

        def _finish(chunk, o, ob):
            """Per-tile mix, accumulation and hole donors (today's epilogue)."""
            t0 = time.perf_counter()
            c = len(chunk)
            cids = mx.array(np.array(chunk, dtype=np.int32))
            mix = mx.take(g_sw, cids, axis=0)[:, None]
            osw = o * mix
            obsw = None
            if ob is not None:
                obsw = ob * mix
            nonlocal g_output, g_output_b
            if host_acc:
                mx.eval(osw, *( [obsw] if obsw is not None else [] ))
                ids = np.array(chunk, dtype=np.int64)
                h_output[ids] += np.array(osw)
                if obsw is not None:
                    h_output_b[ids] += np.array(obsw)
            else:
                src_nt = np.full(nt, c, dtype=np.int32)
                src_nt[np.array(chunk)] = np.arange(c, dtype=np.int32)
                s_nt = mx.array(src_nt)
                g_output = g_output + mx.take(
                    mx.concatenate([osw, zero_out]), s_nt, axis=0)
                if obsw is not None:
                    g_output_b = g_output_b + mx.take(
                        mx.concatenate([obsw, zero_out_b]), s_nt, axis=0)
                mx.eval(g_output, g_output_b)
            if holes_predicted:
                ids = np.array(chunk, dtype=np.int64)
                mx.eval(o)
                hole_t[ids] = np.array(o)
                if ob is not None:
                    mx.eval(ob)
                    hole_bt[ids] = np.array(ob)
            _t("epilogue", t0)

        for c0 in range(0, len(act_tiles), chunk_n):
            _check_cancel(g, d)
            chunk = act_tiles[c0:c0 + chunk_n]
            plain, aff = chunk, []
            if halo is not None and d >= 1:
                t0 = time.perf_counter()
                plain, aff, mwin = [], [], {}
                for ti in chunk:
                    mw = _halo_window(ti)
                    if mw is None:
                        plain.append(ti)
                    else:
                        aff.append(ti)
                        mwin[ti] = mw
                _t("halo_mask", t0)
            if plain:
                o, ob, _ = _compute(plain, None)
                _finish(plain, o, ob)
                del o, ob
            if aff:
                o3, ob, cov = _compute(aff, mwin)
                o, ob = _combine(aff, o3, ob, cov)
                _finish(aff, o, ob)
                del o3, o, ob, cov, mwin

        acc_alpha += sw_d.astype(np.float32)
        if holes_predicted:
            t0 = time.perf_counter()
            hd = from_tiles(hole_t, ny, nx, T, H, W)
            hb = from_tiles(hole_bt, ny, nx, T, H, W)
            best_dist, best_d, best_b = et._update_best_donor(
                best_dist, best_d, best_b, d, sw_d, argmax_d_full, hd, hb, HUGE)
            del hole_t, hole_bt, hd, hb
            _t("holes", t0)
        # (rebound, not ``del``: the per-chunk closures above read these names)
        g_kspec = g_sw = units = bank = None

    t0 = time.perf_counter()
    if host_acc:
        # each accumulator is freed as soon as its frame exists; without a bright
        # pixel the bright frame is all zeros and is never written (memory, s42)
        output = from_tiles(h_output, ny, nx, T, H, W, ex)
        h_output = None
        output_bright = (from_tiles(h_output_b, ny, nx, T, H, W) if any_bright
                         else np.zeros((H, W, Cb), np.float32))
        h_output_b = None
    else:
        output = from_tiles(np.array(g_output), ny, nx, T, H, W)
        output_bright = from_tiles(np.array(g_output_b), ny, nx, T, H, W)
    weight_sum = from_tiles(np.array(g_wsum_tot), ny, nx, T, H, W, ex)
    delta_weight_sum = from_tiles(np.array(g_dwsum_tot), ny, nx, T, H, W, ex)
    _t("download", t0)
    n_waves = g.n_waves

    if emit_log:
        _cv._emit(
            on_progress,
            f"  layered_gather: active_slabs={active_count}/{D_gate}, "
            f"acc_alpha mean={float(acc_alpha.mean()):.3f}, "
            f"holes={int((acc_alpha < 0.02).sum())} pixels"
        )

    if _SKIP_HOLES.get():
        return (
            (output, output_bright, weight_sum, delta_weight_sum, acc_alpha),
            n_waves,
        )

    holes = acc_alpha < 0.02
    if holes.any():
        if not holes_predicted:
            raise RuntimeError(
                "gpu engine: hole prediction disagrees with the accumulated "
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

    return (output, output_bright, weight_sum, delta_weight_sum, acc_alpha), n_waves


def gpu_layers_gather(*, _skip_holes, exact_empty_skip, slab_w, on_progress=None, **kw):
    """:func:`gpu_layered_gather` under the keyword names of
    ``_engine_tiled.tiled_layered_gather``, so that ``_layers.blur_surface`` has
    one gather call for both engines (s42). Holes must be skipped.

    ``exact_empty_skip``: the gather skips a slab whose largest weight is below
    ``_EMPTY_SKIP_THRESH``; the layers need every non-zero slab. Its output is
    linear in each slab's weights, so such a slab gets its own one-slab gather
    (its kernel column, as ``gpu_front_call`` does) with the weights scaled up
    to 1 and the result scaled back. Of the returned tuple only ``output``
    includes those slabs (the layers read nothing else).
    """
    assert _skip_holes
    tok = _SKIP_HOLES.set(True)
    try:
        res = gpu_layered_gather(slab_w=slab_w, on_progress=on_progress, **kw)
        if not exact_empty_skip:
            return res
        output = res[0]
        for d in range(len(slab_w)):
            top = float(slab_w[d].max())
            if 0.0 < top < _cv._EMPTY_SKIP_THRESH:
                one = {**kw, "kernels": kw["kernels"][:, d:d + 1],     # a view
                       "defocus_ratios": np.zeros(1), "_bank_node": d}
                part = gpu_layered_gather(slab_w=slab_w[d:d + 1] / np.float32(top), **one)[0]
                output += part * np.float32(top)
        return (output, *res[1:])
    finally:
        _SKIP_HOLES.reset(tok)


# ---------------------------------------------------------------------------
# s35 Tier C, package C3 (locked-spec-s35-engines.md §2.1 Route A, §3 C3):
# the gpu front call. Everything below is an addition. Inside the 0.5.2
# function ``_gather_body`` the only edit is the C7b ``_SKIP_HOLES`` ContextVar
# holes-skip (two branches; departure DC-17, ACCEPTED BY USER 2026-12-01); the
# 0.5.2 gather and every helper above are otherwise REUSED UNCHANGED here. This function reaches the front convolution through
# ``gpu_layered_gather`` alone and calls no reference convolution entry
# point (fact 5: never ``_apply_kernel``,
# ``_scatter_one_slab_fixed_d_basis``, ``_layered_gather_diffuse``,
# ``_build_image_fft_state``, ``_fftconvolve_hoisted``, ``_irfft2_rows`` or
# ``_kernel_rfft2_staged``). mlx stays a lazy import (spec: "mlx is
# imported only inside functions"): the package imports and the reference
# path renders without it, and the front call inherits the gather's own
# ``import mlx.core`` — the batch constants and the re-entrant cache-limit
# guard of 0.5.2 (``_config_for(N)`` at the resolved front N, ``_CACHE_LOCK``
# inside ``gpu_layered_gather``) apply unchanged to every front gather,
# because this function calls that gather EXACTLY as it is (fact 6: the
# front pass may run at a different N than the back pass in one render; the
# configuration switches per gather exactly as in 0.5.2).
# ---------------------------------------------------------------------------

def gpu_front_call(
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
    """One front call of the gpu engine (Route A, locked-spec-s35-engines.md
    §2.1 / §3 C3): the UNCHANGED 0.5.2 :func:`gpu_layered_gather` driven
    with a ONE-ROW indicator weight stack and the kernel slice
    ``kf_all[:, j:j+1]`` — the gpu mirror of
    :func:`summicron.render._engine_tiled.tiled_front_call`.

    ``kind`` is a test-spy label only — one of ``"colour"``, ``"coverage"``,
    ``"inpaint_colour"``, ``"inpaint_coverage"``; the arithmetic is identical
    for all four (the gather's own bank labels stay
    ``(0, ri, a | "delta", "diffuse" | "bright")`` and
    ``_gpu_kernel_spectra`` is not patched in production).

    Route A facts (spec §0, facts 3-5):

    * ``slab_w`` is the read-region indicator (float32 1.0 inside
      ``region``, 0.0 outside), shape ``(1, H, W)``: inside the region the
      gather's ``out * sw_tile`` multiply is by exactly 1.0, so the tile
      output equals the reference's ``Σ w_ang·conv / max(Σ w_ang, 1e-8)``
      up to FFT round-off. The joint-support flags ``(w_ang > 0) & (sw != 0)``
      then cannot clip spill (fact 3); the exact V2c output-side skip comes
      free (fact 5, §2.2). No per-tile threshold, never a slab weight other
      than the indicator (§2.2 forbidden list).
    * ``kf_all[:, j:j+1]`` is a VIEW, never a copy of a different row and
      never a mirrored/flipped/reused back kernel: slab index 0 carries no
      special meaning (fact 4) — the shared bank's basis builder with ``use_idx=True``
      reads ``kernels[ri, 0] == kf_all[ri, j]``, and the S2 delta / is_delta
      branches are keyed on content under legacy and on the node index
      ``j`` under odd (s37 C3), so row 0 (``_make_delta(Hf)``) still
      maps to the exact ``_make_delta(front_scaled)`` delta unit. The kernel
      bank is the reference bank by construction (both stamp transforms go
      through the same ``ts.slab_bank`` lines; gpu spectra are the ruled
      float32 transforms computed on the GPU, ``_gpu_kernel_spectra``).
    * Front geometry only: ``K = front_scaled``, ``pad = front_pad``, its
      own N from ``tile_n_for_ksize`` and its own tile plan — never the
      back pass's K/pf/pb/pad or tile plan (fact 6, §2.3).
    * Outside the read region the gather's holes path writes a donor or
      ``img_lin`` (fact 5): ALL returned arrays — ``D``, ``Bt`` AND the
      closed-form ``W_j`` — are ZEROED there (``np.where(region, x, 0)``,
      by branch, never the holes donor or ``img_lin``) before returning,
      as the §2.1 "Executor output contract" requires for ``D_j``,
      ``Bt_j`` "(and ``W_j``)". The gather's closed-form sum inside the
      region is returned unchanged; the §2.3 pair byte-equality gate
      compares the two calls of one pair (same region, same unit set), so
      zeroing outside the shared region preserves it exactly — both sides
      are 0.0 outside.

    Returns ``(D, Bt, W_j)``: the diffuse result and the separate bright-stamp
    result of the one gather, each already ``max(wsum, 1e-8)``-divided by
    the gather itself (the executor must NOT divide again), and the
    closed-form ``weight_sum`` (zeroed outside the read region per §2.1)
    for the §2.3 checks. ``threads`` / ``_tile_n`` are the gather's
    test-only hooks, passed through.
    """
    region = np.asarray(region, dtype=bool)
    slab_w = region.astype(np.float32)[None]            # (1, H, W) indicator
    kernels = kf_all[:, j:j + 1]                        # VIEW, row j at index 0
    Hf = int(kf_all.shape[-1])
    img_lin = img_full_pad[front_pad:front_pad + H, front_pad:front_pad + W]
    _tok = _SKIP_HOLES.set(True)
    try:
        output, output_bright, weight_sum, _delta_weight_sum, _acc_alpha = (
            gpu_layered_gather(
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
                # s37 C3: under odd the call knows the node (kernels is a
                # one-row view, so the gather always sees d = 0).
                **({} if box_parity == "legacy" else
                   {"box_parity": box_parity, "_bank_node": int(j)}),
            )
        )
    finally:
        _SKIP_HOLES.reset(_tok)
    # Zero outside the read region (§2.1; never the holes-path donor or
    # img_lin). Inside, the ×1.0 indicator multiply is exact (fact 3).
    # C7b: ``np.where`` already yields float32 (no second copy); the gather
    # outputs die as soon as they are zeroed.
    D = np.where(region[..., None], output, 0).astype(np.float32, copy=False)
    del output
    Bt = np.where(region[..., None], output_bright, 0).astype(
        np.float32, copy=False)
    del output_bright
    W = np.where(region, weight_sum, 0).astype(np.float32)
    return D, Bt, W
