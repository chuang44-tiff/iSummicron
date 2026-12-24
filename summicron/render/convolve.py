"""Bin-and-convolve renderer: apply 4D PSF tensor to an input image.

Pipeline: load -> linearize -> defocus map -> bin-and-convolve -> finalize -> save.
No OpenCV. Float32 throughout. Bilinear kernel interpolation across radial/defocus axes.
"""
from __future__ import annotations

import argparse
import contextvars
import gc
import hashlib
import io
import logging
import math
import os
import platform
import re
import sys
import threading
import warnings
import zipfile
from pathlib import Path
from typing import Callable

import numpy as np
import scipy
import scipy.fft as sp_fft
from scipy.ndimage import affine_transform as ndimage_affine_transform
from scipy.ndimage import rotate as ndimage_rotate
from scipy.ndimage import zoom as ndimage_zoom
from scipy.signal import fftconvolve

from summicron.render import _artifacts as _art
from summicron.render import _scale_guard


# ---------------------------------------------------------------------------
# Typed errors (P1.audit Item 4)
# ---------------------------------------------------------------------------


class TensorValidationError(ValueError):
    """Raised by :func:`load_tensor` when a render tensor fails schema /
    metadata validation. ``ValueError`` subclass so existing
    ``except ValueError`` blocks in CLI shims keep catching it; the
    distinct type lets the GUI surface a tensor-specific error message.
    """


# P1.audit Item 4: schema_version compatibility. Bumped when the on-disk
# tensor layout changes incompatibly. Older tensors without a
# `schema_version` key load with a one-time warning to preserve back-compat
# for pre-0.5 tensors (no key).
# s35 A1 (locked-spec-s35.md §2, layout L-sep): "2.0" adds a separate front
# block with its own box beside the byte-identical v1 keys; the v1 branch
# below stays byte-for-byte.
_SUPPORTED_TENSOR_SCHEMAS = ("1.0", "2.0")

# P1.audit Item 3: progress callback type alias. Bound at module level so
# the slab-loop checkpoints can typecheck without re-importing the API.
_OnProgress = Callable[[str], None] | None


def _emit(on_progress: _OnProgress, msg: str) -> None:
    """Route a per-stage status string to the caller's progress sink, or
    fall back to ``print(msg)`` when no sink was supplied.

    ``on_progress=None`` is the CLI default; in that mode this helper is
    a thin wrapper over the existing ``print()`` calls so stdout stays
    byte-identical to the pre-P1.audit-Item-3 CLI.
    """
    if on_progress is None:
        print(msg)
    else:
        on_progress(msg)

_logger = logging.getLogger(__name__)

# P1.12 R2: depth-layered gather module state. Layered gather is the SOLE
# rendering path (CLI-1a: legacy fallback + vestigial kwargs deleted).
_MAX_ACTIVE_SLABS = 8
_EMPTY_SKIP_THRESH = 0.01

# R-perf-1 I1: slab-batching driver. The depth-layered gather loop processes
# slabs in serial batches of `_SLAB_BATCH_SIZE` to bound RAM. Per-batch
# working set (per_slab_alpha + per_slab_outputs_d/b) is freed at the batch
# boundary; running running argmin buffers carry the holes-fill state across
# batches. R-native-mem item 1 (doc/plan/phase2/section17_native-memory/
# locked-spec-mem.md): default 4 -> 1. Batching was introduced for RAM, not
# speed (section1_perf-research/probe-round-1.md:68); at the gather peak every
# retained slab beyond the first holds 7 planes (alpha + two (H,W,3) outputs),
# about 2 GB at native with batch 4. The output is bit-identical for every
# batch size; N > 1 only costs memory. User-tunable via `--slab-batch-size N`
# (CLI) or `slab_batch_size=` kwarg on render().
_SLAB_BATCH_SIZE = 1

# P1.10.2 Cut 3: bright-pass smoothstep knee half-width. Was a CLI flag
# (--bright-pass-knee) and render() kwarg (bright_knee); demoted to a
# module constant after `project_bright_knee_midtone_crush.md` SUPERSEDED
# established that K is empirically inert at the canonical T=1e9 sentinel.
_BRIGHT_KNEE = 0.20

# Alpha-blend identity-snap knee for the layered-gather path: pixels with
# defocus ratio below this snap to the in-focus (identity) kernel.
D_KNEE_LAYERED = 0.10
# s37 B1 (R11.5 / O-4b): the identity-snap knee in diopters under
# ``back_blend="tent"`` for a tensor that does not store ``back_diopters``
# (v1, v2, hand-built dicts). A v3 file's knee is its first traced node.
D_KNEE_DIOPTERS_V12 = 0.10


def _make_delta(size: int) -> np.ndarray:
    """Exact single-pixel delta at the geometric centre (``size // 2``),
    float32 (renderer's odd-grid convention)."""
    k = np.zeros((size, size), dtype=np.float32)
    k[size // 2, size // 2] = 1.0
    return k


def _bright_stamp(rotated, gain):
    """Bright-pass stamp kernel. ``gain is None`` = peak stamp (today's
    arithmetic, verbatim: the divide, NOT a reciprocal multiply). A float
    ``gain`` = L1 stamp: the L1-normalised kernel times ``gain`` (energy
    conserving; ``rotated`` is L1 = 1)."""
    if gain is None:
        return rotated / max(float(rotated.max()), 1e-10)
    return rotated * np.float32(gain)



# ---------------------------------------------------------------------------
# sRGB transfer functions (IEC 61966-2-1)
# ---------------------------------------------------------------------------

def downres_array(image: np.ndarray, target_long_edge: int) -> np.ndarray:
    """Downsample *image* so its long edge equals *target_long_edge*.

    Never upscales: if the image is already <= target, it is returned unchanged.
    LDR path uses PIL Lanczos (bit-identical to pre-fix for LDR input).
    HDR path (``image.max() > 1.001``) uses ``scipy.ndimage.zoom`` bilinear so
    values above 1.0 survive the resize (the PIL path clips to uint8).
    Accepts and returns float32 HxWxC arrays.
    """
    h, w = image.shape[:2]
    long_edge = max(h, w)
    if long_edge <= target_long_edge:
        return image
    scale = target_long_edge / long_edge
    new_w = max(1, int(round(w * scale)))
    new_h = max(1, int(round(h * scale)))
    _mx = image.max()
    if _mx > 1.001:
        # HDR path: preserve float32 headroom via scipy bilinear zoom.
        zoom_factors = (new_h / h, new_w / w, 1.0)
        if (
            image.ndim == 3
            and np.isfinite(_mx)
            and np.isfinite(image.min())
        ):
            # S33 WP5 (byte-exact): the channel zoom factor is exactly 1.0, so
            # each channel is an independent 2-D bilinear zoom; run them on
            # threads (scipy releases the GIL). Finite data only: with an Inf the
            # 3-D form's zero-weight neighbour term could yield NaN.
            from concurrent.futures import ThreadPoolExecutor

            nch = image.shape[2]
            with ThreadPoolExecutor(max_workers=min(nch, 4)) as _ex:
                chans = list(_ex.map(
                    lambda c: ndimage_zoom(
                        np.ascontiguousarray(image[:, :, c]),
                        zoom_factors[:2], order=1,
                    ),
                    range(nch),
                ))
            return np.stack(chans, axis=-1).astype(np.float32)
        return ndimage_zoom(image, zoom_factors, order=1).astype(np.float32)
    # LDR path: unchanged (bit-identical to pre-fix for LDR input).
    from PIL import Image as _PILImage
    pil = _PILImage.fromarray(
        np.clip(image * 255.0, 0, 255).astype(np.uint8), mode="RGB"
    ).resize((new_w, new_h), _PILImage.LANCZOS)
    return np.asarray(pil, dtype=np.float32) / 255.0


def srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    """Invert the sRGB transfer function.  Input & output in [0, 1]."""
    srgb = np.asarray(srgb, dtype=np.float32)
    return np.where(
        srgb <= 0.04045,
        srgb / 12.92,
        np.power((srgb + 0.055) / 1.055, 2.4),
    ).astype(np.float32)


def linear_to_srgb(linear: np.ndarray) -> np.ndarray:
    """Apply sRGB gamma.  Input & output in [0, 1]."""
    linear = np.asarray(linear, dtype=np.float32)
    return np.where(
        linear <= 0.0031308,
        12.92 * linear,
        1.055 * np.power(np.maximum(linear, 0.0), 1.0 / 2.4) - 0.055,
    ).astype(np.float32)


# ---------------------------------------------------------------------------
# P1.13 K11 — LDR-anchored per-channel band-gated shadow match
# ---------------------------------------------------------------------------

def _ldr_shadow_match_gain(
    render_linear: np.ndarray,
    ldr_primary_linear: np.ndarray,
    shadow_band_hi: float = 0.30,
    smoothstep_width: float = 0.10,
    max_gain: float = 4.0,
    strength: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """K11: per-channel band-gated ratio gain to lift render shadows toward
    LDR-primary per-channel shadow means. Fixes brightness AND color temp /
    chromaticity in a single step.

    Identity by construction:
    - render_chan_mean ~ ldr_chan_mean for every channel + strength=1.0 ->
      gain_c=1.0 (no-op).
    - shape mismatch / < 64 valid shadow pixels -> gain=1.0 (degeneracy).
    - raw_c * strength < 1.0 -> clamp to 1.0 (one-sided lift).
    - raw_c * strength > max_gain -> clamp to max_gain.

    Shadow band defined on LDR-primary LUMA (single mask, shared across
    channels) so band edges don't introduce chromatic halo.

    Args:
        render_linear: (H, W, 3) linear-sRGB; HDR or LDR.
        ldr_primary_linear: (H, W, 3) linear-sRGB in [0, 1].
        shadow_band_hi: LDR-luma cutoff. Default 0.30.
        smoothstep_width: smoothstep transition width. Default 0.10.
        max_gain: per-channel upper clamp. Default 4.0.
        strength: multiplier on raw ratio (default 1.0). >1 overshoots,
            <1 undershoots. Multiplied BEFORE clamp.

    Returns:
        (gain_per_pixel, gains_rgb): gain_per_pixel is (H, W, 3) float32
        with values in [1.0, max_gain]; gains_rgb is (3,) float32 - the
        post-strength, post-clamp per-channel gains for diagnostics.
    """
    # F1: ndim/channel guard — helper is now a public-ish API consumed by
    # tests; reject 2D grayscale or non-RGB inputs gracefully.
    if render_linear.ndim != 3 or render_linear.shape[-1] != 3:
        H, W = render_linear.shape[:2] if render_linear.ndim >= 2 else (0, 0)
        return (
            np.ones((H, W, 3), dtype=np.float32),
            np.ones(3, dtype=np.float32),
        )
    H, W, _ = render_linear.shape
    if ldr_primary_linear.shape != render_linear.shape:
        return (
            np.ones((H, W, 3), dtype=np.float32),
            np.ones(3, dtype=np.float32),
        )

    ldr_luma = (
        0.2126 * ldr_primary_linear[..., 0]
        + 0.7152 * ldr_primary_linear[..., 1]
        + 0.0722 * ldr_primary_linear[..., 2]
    )
    shadow_mask_bool = ldr_luma <= shadow_band_hi
    n_shadow = int(shadow_mask_bool.sum())
    if n_shadow < 64:
        return (
            np.ones((H, W, 3), dtype=np.float32),
            np.ones(3, dtype=np.float32),
        )

    # Smoothstep mask: 1 deep in shadow, 0 above shadow_band_hi.
    lo = max(0.0, shadow_band_hi - smoothstep_width)
    hi = min(1.0, shadow_band_hi)
    t = np.clip((ldr_luma - lo) / max(hi - lo, 1e-6), 0.0, 1.0)
    band_mask = 1.0 - t * t * (3.0 - 2.0 * t)

    gains_rgb = np.zeros(3, dtype=np.float32)
    gain_per_pixel = np.ones((H, W, 3), dtype=np.float32)
    for c in range(3):
        ldr_c_mean = float(np.clip(
            ldr_primary_linear[..., c][shadow_mask_bool].mean(), 1e-6, 1.0
        ))
        rnd_c_mean = float(np.clip(
            render_linear[..., c][shadow_mask_bool].mean(), 1e-6, None
        ))
        # F2: NaN/Inf guard — defense-in-depth (caller's render() already
        # asserts no-NaN, but the helper shouldn't propagate garbage if
        # that ever weakens).
        if not np.isfinite(rnd_c_mean) or rnd_c_mean <= 1e-5:
            gains_rgb[c] = 1.0
            continue
        raw = ldr_c_mean / rnd_c_mean
        boosted = raw * strength
        clamped = float(np.clip(boosted, 1.0, max_gain))
        gains_rgb[c] = clamped
        gain_per_pixel[..., c] = 1.0 + (clamped - 1.0) * band_mask

    return gain_per_pixel, gains_rgb


# ---------------------------------------------------------------------------
# Image loading (HEIC via pillow-heif, JPEG/PNG via Pillow)
# ---------------------------------------------------------------------------

def load_image(path: str | Path) -> np.ndarray:
    """Load an image as float32 RGB in [0, 1] (sRGB gamma, not linearized)."""
    from PIL import Image

    try:
        import pillow_heif
        pillow_heif.register_heif_opener()
    except ImportError:
        pass  # Pillow alone handles JPEG/PNG

    try:
        with Image.open(str(path)) as im:
            im = im.convert("RGB")
            arr = np.asarray(im, dtype=np.uint8)
    except Image.UnidentifiedImageError as exc:
        # PIL.UnidentifiedImageError is an OSError the CLI contract does not
        # map; surface it as the one-line `render:` ValueError.
        raise ValueError(
            f"cannot decode image {path}: {' '.join(str(exc).split())}"
        ) from exc
    return arr.astype(np.float32) / 255.0


# ---------------------------------------------------------------------------
# Memory guard (P1.audit Item 6; R-native-mem items 6-7)
# ---------------------------------------------------------------------------
#
# R-native-mem (doc/plan/phase2/section17_native-memory/locked-spec-mem.md):
# the guard is now an HONEST structural plane-sum estimate (never below the
# measured phys_footprint on the checked scene x size x mode x batch grid) and
# a fixed 12.5 GiB cap. The pixel-only ``MAX_PIXELS`` envelope stays a fast-path
# early gate (``_pixel_guard``, called at the same call site as before so error
# order and "no allocation before rejection" are unchanged); the byte budget
# (``_memory_guard``) runs just after ``scaled_ksize`` is known, before
# ``np.pad`` and every large allocation.
#
# The on-entry "Memory budget" line goes ONLY to ``on_progress`` so CLI stdout
# stays byte-identical (canonical-bench G1 pins).

MAX_PIXELS = 36_000_000  # 6000 x 6000 — fast-path early gate
MAX_BYTES = 25 * 1024**3 // 2  # 12.5 GiB fixed cap (a deterministic constant; CI-safe)
_GIB = 1024**3

# Process baseline outside the numpy plane model: interpreter + numpy/scipy/
# PIL/objc import footprint + allocator slack. The ONLY free constant of the
# back-phase estimator (no fitted per-pixel coefficient there; the front phase
# adds the two fitted _FRONT_UNMODELLED_* constants below). Measured render-entry footprint:
# 0.85 GB at 1024 (Researcher B) and 1.06 GB at native (Researcher A).
PLATFORM_BASE = 1 * _GIB
# Small-array allowance (ys_r/xs_r vectors, per-bin kernels, kernel spectra
# bookkeeping): measured < 0.4 MB at 2048; a flat 1 MiB, NOT per pixel.
_SMALL_ALLOC = 1 << 20

# C6 / OB-9 rework (RULINGS 2026-11-22, OC-1), RE-FIT after C7b (RULINGS
# 2026-11-26 STOP-2/STOP-5): unmodelled resident-set allowance for the FRONT
# phase only, ``_FRONT_UNMODELLED_PLANES * P + _FRONT_UNMODELLED_BASE``.
# The constants are FITTED TO MEASURED peak RSS (/usr/bin/time -l maximum
# resident set size, switch-ON renders, final C7b tree, front phase only):
# fit sizes 2048, 3072 and native 5712x4284 (lens 35 and lens 50 native),
# held-out size 4096 (lens 35 and lens 50, not used in the fit). Worst engine
# per row (reference): 2.834, 4.571, 11.379 / 11.645, held-out 6.313 / 6.524
# GiB; tiled and gpu are lower on every row (probe-ob9.md "C6R" and "C7b").
# The structural term already carried the fit (estimate / worst measured
# RSS: 2048 1.009, 3072 0.981, native 1.002, held-out 1.07 / 1.04 before the
# raise), so the re-fit is a RAISE only: the base from 0.55 to 0.65 GiB (the
# 3072 row had 0.981, under the allocator's ~0.5 GiB run-to-run variation),
# giving estimate / measured 1.04, 1.003, 1.01 and 1.09 / 1.05 on the same
# rows, every one >= 0.98, and a native estimate (11.77 GiB) under the
# 12 GiB cap of the time. Never lowered below a measurement. They never
# apply with front_slabs = 0 (the front-free dict and every protected pin
# stay exactly as before). If a later tree measures any engine above MAX_BYTES
# at native, that is a user STOP under RULINGS.md, not a constant to tune.
_FRONT_UNMODELLED_PLANES = 6
_FRONT_UNMODELLED_BASE = int(0.65 * _GIB)
# s40 T2 (item 5): tiled ``back_halo`` terms, fitted to measured tiled peak RSS at native
# (scripts/s40/mem_phases.py, runs/s40/t2A, kitchen and kitchen_front x lenses 35 / 50 / petzval35):
#   * gather: halo on minus off measured +0.20..+0.34 GiB RSS at back_done and +0.44 GiB peak at
#     v2b_done; the term is 3 Pp (the float32 padded source offsets + the float64 transient) plus
#     ``_HALO_TILED_BASE`` = 0.25 GiB of per-thread masked-spectra scratch, ~0.56 GiB >= 1.10 x 0.44;
#   * taper (H-c): RSS right after the taper is 7.66..7.89 GiB in all six rows (the back / front
#     residue is still resident); the taper phase carries ``_HALO_TILED_TAPER_PLANES`` = 60 P
#     (5.5 GiB at native) of that residue next to its own planes, so pipeline + phase + base =
#     8.8 GiB >= 1.10 x 7.89 at native (checked at 2048 and 3072 too, runs/s40/t2A).
# Never lowered below a measurement; they did not move the cap.
_HALO_TILED_BASE = int(0.25 * _GIB)
_HALO_TILED_TAPER_PLANES = 60
# s42: edge layers on the tiled engine, ``PLANES * P + PADDED * Pp(front box) + BASE``,
# fitted to measured peak RSS of whole "on" renders (2026-12-22, kitchen HEIC with its
# native decode residue, lenses 35 / 50 / petzval35 / petzval85, busy synthetic lower):
#   long edge     2048   2713   4032   5712
#   measured GiB  3.14   4.03   6.24   9.94
#   estimate GiB  3.66   4.52   6.96  11.42   (>= 1.11 x the largest measurement)
# A 24 MP frame fits MAX_BYTES; a larger one is refused with a --downres hint.
# The gpu engine uses the same terms (measured unified peak, max of footprint and RSS, kitchen:
# 3.12 GiB at 2048, 3.76 at 2713 (petzval85), 10.49 at 5712; estimate >= 1.08 x every one).
# The reference engine adds ``REF_SPECTRA * S(front box)`` for its full-frame FFT
# blocks. Measured peak RSS of "on" kitchen renders on it, with the freed blocks
# released inside its gather (from _LAYER_RELEASE_PIXELS up):
#   long edge     2048   2713   4032   5712
#   measured GiB  3.13   3.80   5.90  11.67
#   estimate GiB  3.71   4.63   7.17  11.87
# At 5712 px peak RSS varies from run to run: 9.25 to 11.67 GiB over seven runs
# (three lenses), so the margin of that estimate there is only 1.7%.
_EDGE_LAYERS_PLANES = 85
_EDGE_LAYERS_PADDED = 8
_EDGE_LAYERS_BASE = int(1.5 * _GIB)
_EDGE_LAYERS_REF_SPECTRA = 4
# s44 (wedge_blend="linear", tiled and gpu): a slab's kernel bank holds up to
# 8x the spectra and the gpu weight planes are float32. Measured peak of "on"
# kitchen renders at 5712 px, four tensors of the three full-size lenses:
# tiled <= 10.71 GiB, gpu <= 10.93 GiB (estimate 11.92, >= 1.09 x).
_EDGE_LAYERS_BLEND = int(0.5 * _GIB)
# The reference front pass (no edge layers) caches one weight crop per radial
# bin and wedge; 64 blended wedges take 0.75 GiB at 5712 px against 0.36.
_FRONT_BLEND_REF = int(0.4 * _GIB)
# The reference engine's "on" render with blended angles (lens 35, kitchen,
# 5712 px): max RSS 12.18 GiB (13,076,447,232 bytes) against 11.87 without
# this term; estimate 12.37 (>= 1.01 x), under the 12.5 GiB cap.
_EDGE_LAYERS_BLEND_REF = int(0.5 * _GIB)
# The gpu back pass without edge layers, one depth filling a 5712 px frame (a
# full kernel bank): unified peak 10.6 GiB against 9.93 without this term
# (tiled stays under it, 8.8 GiB).
_BACK_BLEND_GPU = int(1.2 * _GIB)


class MemoryBudgetError(RuntimeError):
    """Raised when the estimated peak exceeds the byte budget.

    ``suggested_downres`` is the largest long edge (multiple of 64, >= 256)
    whose estimate fits the budget at the same aspect ratio and parameters
    (``kernel_size`` held fixed — conservative), or ``None`` if none fits.
    """

    def __init__(self, message: str, *, estimated_bytes: int,
                 budget_bytes: int, suggested_downres: int | None) -> None:
        super().__init__(message)
        self.estimated_bytes = int(estimated_bytes)
        self.budget_bytes = int(budget_bytes)
        self.suggested_downres = suggested_downres


def _budget_bytes() -> int:
    """Byte budget, read per call: ``ISUMMICRON_MAX_BYTES`` or ``MAX_BYTES``."""
    raw = os.environ.get("ISUMMICRON_MAX_BYTES")
    if raw is None:
        return int(MAX_BYTES)
    try:
        val = int(raw)
    except ValueError:
        val = 0
    if val <= 0:
        raise ValueError(
            f"ISUMMICRON_MAX_BYTES must be an integer > 0 (bytes); got {raw!r}"
        )
    return val


def _fft_geometry(h: int, w: int, kernel_size: int, *, padded: bool = False) -> dict:
    """Shared FFT/padding geometry for the estimator and the FFT hoist.

    ``h, w`` are the unpadded image dims (or, with ``padded=True``, the
    already-padded buffer dims). Returns ``pad``, ``padded_shape``,
    ``full_shape`` (linear-conv shape), ``fshape`` (next-fast-len FFT shape;
    what scipy's ``fftconvolve`` picks) and ``spec_shape`` (rfft2 output).
    """
    k = int(kernel_size)
    pad = k // 2
    if padded:
        hp, wp = int(h), int(w)
    else:
        hp, wp = int(h) + 2 * pad, int(w) + 2 * pad
    full = (hp + k - 1, wp + k - 1)
    fshape = (
        sp_fft.next_fast_len(full[0], real=True),
        sp_fft.next_fast_len(full[1], real=True),
    )
    return {
        "pad": pad,
        "padded_shape": (hp, wp),
        "full_shape": full,
        "fshape": fshape,
        "spec_shape": (fshape[0], fshape[1] // 2 + 1),
    }


def _estimate_peak_breakdown(
    h: int, w: int, d: int, *,
    occlusion: bool = False,
    kernel_size: int = 183,
    n_radial: int = 12,
    slab_batch_size: int | None = None,
    front_slabs: int = 0,
    front_kernel_size: int = 183,
    engine: str = "reference",
    back_halo: bool = False,
    edge_layers: bool = False,
) -> dict:
    """Structural plane-sum projection of the render's peak working set.

    s40 (0.5.5): ``engine`` names the engine the estimate is for. Every
    constant here is the REFERENCE engine's and stays untouched. ``back_halo``
    adds the ``back_halo`` term of the named engine: reference = the per-slab
    masked buffer set + its spectra inside the back gather and both V2b
    gathers, plus the H-c taper phase; tiled and gpu = their own measured fit
    (``_HALO_TILED_*``, see the comment there; gpu: runs/s40/t2B/gpu_mem_halo_{a,c}.json). With ``back_halo=False`` every number
    is exactly as before.

    Units: ``P`` = one unpadded float32 plane (``H*W*4`` B), ``Pp`` = one
    padded plane, ``S`` = one complex64 rfft2 spectrum (``fshape0 *
    (fshape1//2+1) * 8`` B; also bounds one real ``fshape`` plane). Every term
    cites the ``convolve.py`` / ``_layered_composite.py`` line family it models
    and counts only buffers live at that line. WORST CASE: all ``d`` slabs and
    all ``n_radial`` bins active. The back phases carry no fitted coefficient
    (the one free constant there is ``PLATFORM_BASE``); the FRONT phase adds
    ``_FRONT_UNMODELLED_PLANES`` and ``_FRONT_UNMODELLED_BASE``, constants
    fitted to measured peak RSS (front phase only).

    Returns a dict with ``pipeline``, ``prep``, ``gather``, ``over`` (0 when
    ``occlusion`` is False), ``base`` and ``total``::

        total = pipeline + max(prep, gather, over) + base

    ``pipeline`` holds the planes that exist outside the phases (``img_lin``
    3P, ``depth_m`` P, ``dmap`` P). Each phase is the max over its sequential
    sub-phases (a transient counts only alongside what is live at that line).

    Outside the model (see the module docs): the native HEIC load (the HDR
    payload before ``render()``), monocular depth (torch model resident) and
    the Core Image tonemap leak after ``render()``.
    """
    h, w, d = int(h), int(w), int(d)
    nr = int(n_radial)
    geo = _fft_geometry(h, w, kernel_size)
    hp, wp = geo["padded_shape"]
    f0, f1 = geo["spec_shape"]
    P = h * w * 4
    Pp = hp * wp * 4
    S = f0 * f1 * 8
    batch = max(1, min(int(slab_batch_size or _SLAB_BATCH_SIZE), d))

    # Caller-held planes: img_lin (3P) and depth_m (P). ``dmap`` (P, built by
    # np.interp inside render(), :1603) lives through every phase, so it is
    # added to each phase below (keeps ``tracemalloc delta <= max(phases)``
    # exact; the total is the same 5P as counting it here).
    pipeline = 3 * P + P

    # --- prep (render() :1686-1760) -------------------------------------
    # Live through prep: radial_frac_map P (:1641), wedge_idx int32 P (:1670),
    # img_padded 3Pp (:1686).
    r_pre = 2 * P + 3 * Pp
    # bright split (:1702-1727): lum Pp, region-aware bright weight (~5 Pp
    # temporaries inside), bright_mask Pp, img_bright_padded + img_diffuse_padded.
    prep_bright = r_pre + 6 * Pp + 5 * Pp
    # fft_build (:1734, _build_image_fft_state): 3 padded buffers done; img_F
    # and img_diffuse_F spectra (3S each) done while img_bright_F builds
    # (3S list + 3S np.stack) + 1S pocketfft zero-pad/scratch.
    r_pad = 2 * P + 9 * Pp
    prep_fft = r_pad + 6 * S + 6 * S + S
    # compute_slab_weights (:802-863): spectra built; slab_w (D,H,W) + per-slab
    # temporaries (~6P) in the loop, or slab_w + quotient + wsum at the end
    # (the rebinding frees the input before ``astype``).
    prep_slab_w = r_pad + 9 * S + max(d * P + 6 * P, 2 * d * P + 4 * P)
    prep = max(prep_bright, prep_fft, prep_slab_w) + P + _SMALL_ALLOC  # + dmap

    # --- gather (_layered_gather_diffuse :1216-1405; OFF and ON regime-a) ---
    # Resident: radial P, wedge P, 9 padded planes, 9 spectra, slab_w (D,H,W).
    r_g = 2 * P + 9 * Pp + 9 * S + d * P
    accum = 9 * P  # output 3P, output_bright 3P, weight_sum, delta_weight_sum, acc_alpha (:1248-1254)
    # entry: np.argmax(slab_w, axis=0) copies the (D,H,W) array and returns
    # int64 (2P) before the int32 cast (P) (:1266).
    gather_entry = r_g + accum + d * P + 3 * P
    # steady state through the loop: argmax_d_full P + best_d_dist P +
    # best_d_color_d/b 6P (:1266-1271).
    r_loop = r_g + accum + 8 * P
    # per active slab: out_d 3P + out_b_d 3P + wsum_d P + delta_wsum_d P (:1313-1316)
    # + alpha_d P; stale loop locals of the previous slab stay bound until
    # rebound (wsum_d_safe P, dist_d_for_this P, dist_masked_d P, validity_d +
    # better P/2: ~3.5P, :1338/:1365-1369); the other (batch-1) slabs of the
    # batch are retained at 7P each (:1352-1355).
    slab_cur = 9 * P + 7 * P // 2 + (batch - 1) * 7 * P
    # _scatter_one_slab_fixed_d_basis (:1170-1213): dense basis_w (Nr,H,W)
    # (:1194) lives for the whole scatter.
    # (i) its build (:773-793): peak transient ~12P beyond basis_w itself
    #     (measured by tracemalloc: ri_lo/ri_hi, rc_lo/rc_hi/span/t, yy/xx,
    #     fancy-index copies).
    basis_build = nr * P + 12 * P
    # (ii) per-(ri,a) FFT step (_apply_kernel :1128-1166): w P, angular_mask P,
    #     w_ang P, two kernel spectra 2S, product S + irfft2 out S + 1S pocketfft
    #     internals (:1155-1166), crop astype P + w_ang*crop P.
    fft_step = nr * P + 5 * P + 5 * S
    # s40 H-a (reference term): one masked buffer set (9 Pp) + the mask and
    # padded dsrc (2 Pp) + its 9 spectra + the held masked outputs and the
    # coverage / fallback results (28 P after the T1 refit) sit on top of the slab step.
    halo_on = bool(back_halo) and engine in ("reference", "tiled", "gpu")
    if bool(back_halo) and engine in ("tiled", "gpu"):
        # T2 tiled / gpu term, a MEASURED fit (item 5). tiled: runs/s40/t2A. gpu: runs/s40/t2B/
        # gpu_mem_halo_{a,c}.json (native and 2048, 3 lenses x kitchen / kitchen_front): unified
        # peak 10.0-10.26 GiB with halo on == off (front phase, estimate 11.77), back_main RSS
        # <= 7.90 GiB, v2b <= 8.14 GiB, taper <= 7.62 GiB (CPU), MLX +0.06 GiB; the fit gives 9.93 GiB
        # front-free (>= 1.10 x the 8.14 GiB back phase) and 11.77 with the front phase.
        # Per-tile masked spectra live per worker thread, so the full-frame cost is the padded source offsets (float32 dsrc_pad + the float64 dsrc
        # transient, 3 Pp) plus ``_HALO_TILED_BASE`` of thread scratch (fitted to measured tiled
        # RSS, see the constants' comment).
        halo_slab = 3 * Pp + _HALO_TILED_BASE
    elif halo_on:
        # engine == "reference" (T1 fit).
        # T1 fix-round refit: +16 P so est delta >= measured 0.535 GiB (front-free 2048).
        halo_slab = 11 * Pp + 9 * S + 28 * P
    else:
        halo_slab = 0
    gather_slab = r_loop + slab_cur + max(basis_build, fft_step) + halo_slab
    # batch-boundary streaming holes-fill (:1357-1378): all batch slabs held
    # (7P each) + per-slab int32 temporaries (~5P) + np.where colour copies 3P.
    gather_fill = r_loop + 9 * P + batch * 7 * P + 9 * P
    # render() tail after the gather (:1826-1921): accumulators 9P, output =
    # output + output_bright 3P, alpha P, blend products 3P+3P+3P,
    # output_linear copy 3P, (slab_w and, for OFF, the spectra still bound).
    tail_res = r_pad + d * P + (0 if occlusion else 9 * S)
    gather_tail = tail_res + accum + 3 * P + P + 9 * P + 3 * P
    gather = max(gather_entry, gather_slab, gather_fill, gather_tail) + P + _SMALL_ALLOC  # + dmap

    # --- over (ON, regime-b; _layered_composite :297-577) -----------------
    over = 0
    if occlusion:
        # Resident: radial P, wedge P, 9 padded planes, slab_w; the 9
        # spectra are DROPPED (S5, :381); gather returns 9P of accumulators.
        r_o = 2 * P + 9 * Pp + d * P + accum
        # entry: s_full P (+ ~9P selector temporaries, :106-143), s_active
        # P/4, np.argmax(slab_w) copy D*P + int64 2P (:397).
        over_entry = r_o + P + P // 4 + max(9 * P, d * P + 3 * P)
        # held across the OVER loop: s_full P, argmax_d P, coc_px P,
        # _interior_cover P, edge/boundary_band/s_reach 3 x P/4, acc_c 3P,
        # acc_a P (:397-452).
        hold = 9 * P
        # dense OVER basis_w (:459) + its build transients.
        over_basis = r_o + hold + nr * P + 12 * P
        # per-slab (:461-547): H_d P (+2P where/maximum temporaries),
        # premult 3P, premult_pad 3Pp (+ the previous slab's 3Pp until
        # rebound), matte_pad Pp, conv_c 3P, conv_a P (:474-519); fused OVER
        # scatter (_over_scatter_slab :238-255): prem_F 3S + matte_F S + buf S
        # + ker_F S + irfft2 out S + 1S pocketfft (:238-251), w P, w_ang P,
        # crop astype P + product P (:264-279, :252).
        # The previous slab's conv_c 3P / conv_a P / one_minus_acc P stay bound
        # (layer_premult_c, layer_alpha, one_minus_acc) until rebound: +5P.
        stale_o = 5 * P
        over_setup = (
            r_o + hold + nr * P + stale_o + 3 * P + 3 * P + 6 * Pp + Pp + 4 * P
        )
        over_fft = (
            r_o + hold + nr * P + stale_o + P + 3 * P + 3 * Pp + Pp + 3 * P + P
            + 8 * S + 4 * P
        )
        # OVER fold temporaries (:545-547): 3P product + 3P new acc_c, 2P acc_a.
        over_fold = (
            r_o + hold + nr * P + stale_o + 3 * P + 3 * Pp + Pp + 4 * P + 8 * P
        )
        over_loop = max(over_setup, over_fft, over_fold)
        # tail (:566-575): out_over 3P (+ divide/clip/astype temporaries ~4P),
        # s*out_over 3P, (1-s)*off 3P + P, sum 3P, astype 3P.
        over_tail = r_o + hold + 13 * P + 3 * P
        over = max(over_entry, over_basis, over_loop, over_tail) + P + _SMALL_ALLOC  # + dmap

    # --- front (s35 B3, §2.8; C7-restructured phase; 0 unless the second
    # guard call asks for it) ---------------------------------------------
    # The Tier B front-over composite (_front.front_composite + the V2b
    # band gathers, locked-spec-s35-composite.md §2.1/§2.8), counted for the
    # C7 code (RULINGS 2026-11-26 STOP-2): free back-phase buffers first,
    # stream per slab / per buffer, accumulate in place, hoist the V2c
    # image spectra once and free the padded sources. The phase is the MAX
    # of its sequential sub-moments (a transient counts only alongside what
    # is live at that line):
    #   * V2b (_v2b_behind): the back padded planes (9 Pp) + their 9 back
    #     spectra + slab_w (d*P) + the post-snap planes stay alive across
    #     it (§0 fact 11); C7 builds ONE masked buffer set at a time — the
    #     colour set (9 Pp + its 9 hoisted S) is freed before the coverage
    #     set (6 Pp + its 9 S) exists, the colour results (6 P) still held;
    #   * the front_slab_weights temporaries (FIX-4, as measured: two
    #     sequential calls, each peaking at ~4*fs*P + ~6P on the post-snap
    #     resident set);
    #   * the row loop of front_composite: the resident set is the plan
    #     (omega fs*P + w_f fs*P — FIX-4, both pinned by the §2.1
    #     by-identity contract; img_padded 3 Pp_f; the cached bright split
    #     weight 1 Pp_f; u / a_f / b / m_f 4 P; kf_all) + the survivors
    #     (back_out 3P, B_m 3P, the in-place accumulators C_F 3P / A_F P /
    #     col_i 3P / cov_i P, alpha / dmap / radial / wedge 4P, the bool
    #     masks ~P) + ONE per-row moment: colour = the masked buffers
    #     (om_pad + 3 colour sets = 10 Pp_f) with their 9 image spectra and
    #     the kernel-FFT step (5 S_f + weights ~10 P); coverage = 7 Pp_f +
    #     14 S_f + 13 P; steady V2c rows carry the TWO hoisted inpaint
    #     spectra states (18 S_f) plus the step (5 S_f) + 18 P outputs;
    #     row 1 pays the five inpaint padded buffers (16 Pp_f with the
    #     padded u) while it hoists them. The pre-C7 split planes
    #     (img_bright/img_diffuse, 6 Pp_f) and inpaint buffers (15 Pp_f)
    #     are NOT resident any more (C7 lazy: built on read only where a
    #     reader touches them, freed with the caller's local reference);
    #   * the composite tail: B_prime 3P, r/mrc/bc 3P, B_i 3P + quotient,
    #     numerator/out/where ~9P on the resident set.
    # Only counted when requested, so the default dict (and its key set) is
    # unchanged for every existing caller.
    front = 0
    if int(front_slabs) > 0:
        fs = int(front_slabs)
        geo_f = _fft_geometry(h, w, int(front_kernel_size))
        hp_f, wp_f = geo_f["padded_shape"]
        f0_f, f1_f = geo_f["spec_shape"]
        Pp_f = hp_f * wp_f * 4
        S_f = f0_f * f1_f * 8
        # Front kernel bank kf_all = (R, F+1, Hf, Hf) float32 (the plan);
        # back kernel bank (R, D, k, k) float32, held across V2b.
        kf_f = nr * fs * int(front_kernel_size) ** 2 * 4
        kf_b = nr * d * int(kernel_size) ** 2 * 4
        # V2b (C7 streamed): one masked set + its spectra at a time.
        hold_b = 3 * P + P + d * P + 9 * Pp + 9 * S  # + dmap below
        loop_b = 9 * P + 8 * P + (9 * P + 7 * P // 2)
        v2b_colour = hold_b + kf_b + 9 * Pp + 9 * S + loop_b
        v2b_cov = hold_b + kf_b + 6 * Pp + 9 * S + loop_b + 6 * P
        v2b = max(v2b_colour, v2b_cov) + halo_slab
        # FIX-4 (RULINGS 2026-11-20, STOP-4): the front_slab_weights
        # temporaries, counted as rendered (two sequential calls; max is
        # one call's peak on the post-snap resident set, before any padded
        # front buffer exists).
        slabw = (3 * P + P + d * P) + 4 * fs * P + 6 * P
        # Row loop (worst single moment, C7 resident set).
        plan_core = 2 * fs * P + 4 * Pp_f + 4 * P + kf_f
        surv = 19 * P
        row_colour = 10 * Pp_f + 14 * S_f + 10 * P
        row_cov = 7 * Pp_f + 14 * S_f + 13 * P
        row_inpaint = 23 * S_f + 18 * P
        row_hoist = 16 * Pp_f + 18 * S_f
        rows = plan_core + surv + max(row_colour, row_cov,
                                      row_inpaint, row_hoist)
        # The composite tail on the resident set.
        tail = plan_core + surv + 20 * P
        front = (
            max(v2b, slabw, rows, tail) + P + _SMALL_ALLOC  # + dmap
            # measured-RSS allowance for the unmodelled front resident set
            # (thread scratch, allocator slack): fitted to measured peak RSS
            # of the C7b tree, see the _FRONT_UNMODELLED_* comment above.
            + _FRONT_UNMODELLED_PLANES * P + _FRONT_UNMODELLED_BASE
        )

    # s40 H-c (all engines; tiled / gpu add a term): after the back / front passes, on the final
    # linear output: ``out`` 3P + its float32 copy 3P + dmap P + the taper
    # temporaries (k == 1: float64 depth/filters/EDT planes ~30 P; k > 1:
    # native float32 maps and masks ~14 P).
    halo_taper = 0
    if halo_on:
        _k_t = max(1, -(-max(h, w) // 2048))
        halo_taper = 7 * P + (30 if _k_t == 1 else 14) * P + _SMALL_ALLOC
        if engine in ("tiled", "gpu"):
            halo_taper += _HALO_TILED_TAPER_PLANES * P

    # s42: the edge-layer path replaces the prep / gather / front phases
    # (all engines; a fit to measured peak RSS, see ``_EDGE_LAYERS_*``).
    layers = 0
    if edge_layers:
        geo_f = _fft_geometry(h, w, int(front_kernel_size))
        hp_f, wp_f = geo_f["padded_shape"]
        layers = (_EDGE_LAYERS_PLANES * P + _EDGE_LAYERS_PADDED * hp_f * wp_f * 4
                  + _EDGE_LAYERS_BASE)
        if engine == "reference":
            f0_f, f1_f = geo_f["spec_shape"]
            layers += _EDGE_LAYERS_REF_SPECTRA * f0_f * f1_f * 8
        prep = gather = over = front = halo_taper = 0

    out = {
        "pipeline": pipeline,
        "prep": prep,
        "gather": gather,
        "over": over,
        "base": PLATFORM_BASE,
        "total": pipeline + max(prep, gather, over, front, halo_taper, layers)
        + PLATFORM_BASE,
    }
    if edge_layers:
        out["edge_layers"] = layers
    if int(front_slabs) > 0:
        out["front"] = front
    if halo_on:
        out["back_halo"] = halo_taper
    return out


def _estimate_peak_bytes(
    h: int, w: int, d: int, *,
    occlusion: bool = False,
    kernel_size: int = 183,
    n_radial: int = 12,
    slab_batch_size: int | None = None,
    front_slabs: int = 0,
    front_kernel_size: int = 183,
    engine: str = "reference",
    back_halo: bool = False,
    edge_layers: bool = False,
) -> int:
    """Projected peak bytes (``_estimate_peak_breakdown(...)["total"]``).

    See :func:`_estimate_peak_breakdown` for the model and what it excludes.
    """
    return int(_estimate_peak_breakdown(
        h, w, d, occlusion=occlusion, kernel_size=kernel_size,
        n_radial=n_radial, slab_batch_size=slab_batch_size,
        front_slabs=front_slabs, front_kernel_size=front_kernel_size,
        engine=engine, back_halo=back_halo, edge_layers=edge_layers,
    )["total"])


def _pixel_guard(h: int, w: int, d: int | None = None, **kw) -> None:
    """Fast-path early gate: reject > ``MAX_PIXELS`` before any allocation.

    When ``d`` (and the ``_estimate_peak_bytes`` keywords) are given, the
    ``--downres`` suggestion also fits the byte budget, so following it
    passes both guards. Without them the suggestion is pixel-only.
    """
    if h * w > MAX_PIXELS:
        sug = _pixel_downres(h, w)
        if d is not None:
            mem = _suggest_downres(h, w, d, _budget_bytes(), **kw)
            if mem is not None:
                sug = min(sug, mem)
        raise RuntimeError(
            f"Image too large: {h}x{w} = {h * w} pixels > {MAX_PIXELS}; "
            f"pass --downres {sug} to reduce."
        )


def _pixel_downres(h: int, w: int) -> int:
    """Largest long edge (multiple of 64, >= 64) whose ``downres_array``
    output (aspect-preserving, rounded) is within ``MAX_PIXELS``."""
    long_edge = max(h, w)
    le = max(64, int((long_edge * (MAX_PIXELS / (h * w)) ** 0.5) // 64) * 64)
    while le > 64:
        sc = le / long_edge
        if max(1, round(h * sc)) * max(1, round(w * sc)) <= MAX_PIXELS:
            break
        le -= 64
    return le


def _suggest_downres(h: int, w: int, d: int, budget: int, **kw) -> int | None:
    """Largest long edge (multiple of 64, >= 256) that fits ``budget``."""
    long_edge = max(h, w)
    scale_h, scale_w = h / long_edge, w / long_edge

    def fits(le: int) -> bool:
        hh = max(1, int(round(scale_h * le)))
        ww = max(1, int(round(scale_w * le)))
        return _estimate_peak_bytes(hh, ww, d, **kw) <= budget

    lo, hi = 256 // 64, max(256 // 64, (long_edge - 1) // 64)
    if not fits(lo * 64):
        return None
    while lo < hi:  # largest m in [lo, hi] with fits(m*64) (monotone)
        mid = (lo + hi + 1) // 2
        if fits(mid * 64):
            lo = mid
        else:
            hi = mid - 1
    return lo * 64


def _blend_term(wedge_blend: bool, *, edge_layers: bool = False,
                front_slabs: int = 0, engine: str = "reference") -> int:
    """The fixed blended-angle term ``_memory_guard`` adds to the estimate, by path."""
    # s44: the blend terms, per path (the reference layers were first taken to
    # need none; a 5712 px measurement showed they do)
    if wedge_blend and edge_layers and engine != "reference":
        return _EDGE_LAYERS_BLEND
    if wedge_blend and edge_layers:
        return _EDGE_LAYERS_BLEND_REF
    if wedge_blend and front_slabs and engine == "reference":
        return _FRONT_BLEND_REF
    if wedge_blend and not (edge_layers or front_slabs) and engine == "gpu":
        return _BACK_BLEND_GPU
    return 0


def _memory_guard(
    h: int, w: int, d: int, *,
    on_progress: _OnProgress = None,
    occlusion: bool = False,
    kernel_size: int = 183,
    n_radial: int = 12,
    slab_batch_size: int | None = None,
    front_slabs: int = 0,
    front_kernel_size: int = 183,
    engine: str = "reference",
    back_halo: bool = False,
    edge_layers: bool = False,
    wedge_blend: bool = False,
) -> None:
    """Reject renders projected to exceed the byte budget.

    Runs ``_pixel_guard`` first (so direct 3-positional callers keep their
    behaviour), then compares :func:`_estimate_peak_bytes` with
    :func:`_budget_bytes`. Raises :class:`MemoryBudgetError` (a
    ``RuntimeError``; the CLI exits 2) with a ``--downres`` suggestion.

    s35 A5 (E7): the SECOND guard call — the signed front pass — passes
    ``front_slabs > 0`` (front rows including the focus row) and the front
    box as ``front_kernel_size``; the estimator then adds the ``front``
    phase and the raised error names the front pass. The first call keeps
    its defaults, so every front-free render is guarded exactly as before.
    """
    kw = dict(occlusion=occlusion, kernel_size=kernel_size,
              n_radial=n_radial, slab_batch_size=slab_batch_size,
              front_slabs=front_slabs, front_kernel_size=front_kernel_size,
              engine=engine, back_halo=back_halo)
    if edge_layers:
        kw["edge_layers"] = True
    _pixel_guard(h, w, d, **kw)
    budget = _budget_bytes()
    extra = _blend_term(wedge_blend, edge_layers=edge_layers,
                        front_slabs=front_slabs, engine=engine)
    peak_bytes = _estimate_peak_bytes(h, w, d, **kw) + extra
    # G1 bit-id: only emit the budget diagnostic when a caller registered
    # a progress sink (CLI path keeps canonical-bench stdout byte-identical).
    if on_progress is not None:
        on_progress(
            f"  Memory budget: H={h} W={w} D={d} → "
            f"~{peak_bytes / _GIB:.2f} GiB peak; cap {budget / _GIB:.1f} GiB."
        )
    if peak_bytes > budget:
        sug = _suggest_downres(h, w, d, budget - extra, **kw)
        if sug is not None:
            hint = f"pass --downres {sug}"
        elif budget < PLATFORM_BASE:
            hint = ("budget below the fixed platform overhead; "
                    "raise ISUMMICRON_MAX_BYTES")
        else:
            hint = "pass --downres N (smaller than 256)"
        # s44: a reference render with a blend term of its own names the other engines
        other = ("" if engine != "reference" or not extra or sug is None
                 else ", or use --engine tiled or --engine gpu")
        raise MemoryBudgetError(
            f"Render would exceed {budget / _GIB:.1f} GiB budget "
            f"(estimated {peak_bytes / _GIB:.2f} GiB at "
            f"H={h} W={w} D={d}"
            f"{', front pass' if int(front_slabs) > 0 else ''}); {hint}"
            f"{'' if sug is None and budget < PLATFORM_BASE else ' to reduce'}{other}.",
            estimated_bytes=peak_bytes, budget_bytes=budget,
            suggested_downres=sug,
        )


# ---------------------------------------------------------------------------
# P1.10: region-aware bright-pass weight (morphological top-hat × smoothstep)
# ---------------------------------------------------------------------------

def _compute_region_aware_bright_weight(
    lum: np.ndarray,
    bright_thresh: float,
    region_size: int,
    region_floor: float,
    region_norm_pct: float,
) -> np.ndarray:
    """Region-aware bright-pass weight.

    Multiplies the existing luminance smoothstep by a morphological-white-top-
    hat detector (``L − opening(L, region_size)``), normalized by its
    ``region_norm_pct``-th percentile and floor-blended for safety on large
    uniform highlights. Returns ``(H, W)`` float32 in ``[0, 1]``.

    ``region_size <= 0`` is the kill-switch — returns the smoothstep alone,
    bit-identical to the pre-P1.10 inline path. See
    ``doc/plan/phase1/section16/locked-spec-P1_10.md`` § 4.

    P1.10.2 Cut 3: bright-pass-knee parameter dropped; reads module constant
    ``_BRIGHT_KNEE = 0.20`` directly.
    """
    K = _BRIGHT_KNEE
    bw_lum = np.clip(
        (lum - (bright_thresh - K)) / (2.0 * K + 1e-12), 0.0, 1.0
    )
    bw_lum = bw_lum * bw_lum * (3.0 - 2.0 * bw_lum)  # smoothstep — UNCHANGED
    if region_size <= 0:
        return bw_lum.astype(np.float32)             # KILL-SWITCH
    from scipy.ndimage import grey_opening

    from summicron._strips import pmap, strips
    opened = np.empty_like(lum)

    def _open(s):       # in row strips; an opening reads size - 1 rows each side
        lo = max(0, s.start - region_size)
        opened[s] = grey_opening(lum[lo:s.stop + region_size], size=region_size)[
            s.start - lo:s.stop - lo]

    if np.isnan(lum).any():     # scipy's result then depends on the lines before
        opened = grey_opening(lum, size=region_size)
    else:
        pmap(_open, strips(len(lum)))
    th = np.maximum(lum - opened, 0.0)
    # T8: use nanpercentile so a stray NaN/Inf in `lum` does not poison the
    # global anchor (spec § 7 NaN/Inf safety). Falls back to 1e-6 floor if
    # the entire input is non-finite.
    p = float(np.nanpercentile(th, region_norm_pct))
    th_anchor = max(p if np.isfinite(p) else 0.0, 1e-6)
    th_norm = np.clip(th / th_anchor, 0.0, 1.0)
    th_clipped = region_floor + (1.0 - region_floor) * th_norm
    return (bw_lum * th_clipped).astype(np.float32)


# ---------------------------------------------------------------------------
# Load 4D tensor
# ---------------------------------------------------------------------------

class _OnceNpz:
    """Read-only view of an open NpzFile that inflates each member at most once.

    ``np.load`` re-reads and re-inflates a zip member on every access, so the
    v2 branch of :func:`load_tensor` used to decompress ``kernels`` and
    ``kernels_front`` twice (once in ``validate_v2``, once when assembling
    the result — review-A1 fix 5). This view materialises one owned array per
    member and hands it to every reader. Members that no rule asks for are
    never inflated (an unknown or oversized junk member costs nothing).
    ``_ascii_scalar`` lives in ``ray_kernel`` (the single shared helper).
    """

    def __init__(self, data):
        self.files = list(data.files)
        self._data = data
        self._cache = {}

    def __getitem__(self, key):
        try:
            return self._cache[key]
        except KeyError:
            arr = self._cache[key] = np.asarray(self._data[key])
            return arr


def _is_default_tensor(path) -> bool:
    """True iff ``path`` resolves to one of the wheel-shipped tensors.

    Never raises: a missing artifact / unresolvable path is simply "not the
    default" (so the schema_version warning still fires for foreign files).
    """
    try:
        from summicron.render._artifacts import LENS_ARTIFACTS, default_tensor_path

        p = Path(path).resolve()
        return any(p == default_tensor_path(k).resolve() for k in LENS_ARTIFACTS)
    except (OSError, ValueError, FileNotFoundError, TypeError):
        return False


_PITCH_FACTOR = 1.4422  # mirrors scripts/build_psf/build_raytrace_tensor.py PITCH_FACTOR
_HINT = '(see summicron/render/README.md, "Tensor export contract")'
_U2_NOTE = ("note: tensor schema 1.0 has no front-of-focus nodes; front_focus ignored, "
            "nearer-than-focus pixels use the folded back kernels")


def _npz_facts(data: bytes) -> dict:
    """Identity and scale facts of a raw ``.npz`` (never raises)."""
    out: dict = {}
    try:
        z = np.load(io.BytesIO(data), allow_pickle=False)
        names = set(z.files)
    except Exception:
        return out
    for k in ("lens_name", "corpus_ref_long_edge", "efl_mm", "pixel_pitch_um", "front_pixel_pitch_um", "kernels_sha256"):
        try:
            v = z[k] if k in names else None
            if k in ("lens_name", "kernels_sha256"):
                v = str(v) if v is not None and v.ndim == 0 and v.dtype.kind == "U" else None
            if v is not None:
                out[k] = v
        except Exception:
            pass
    return out


def _sanitise_name(raw) -> str:
    return re.sub(r"[^A-Za-z0-9.-]", "", str(raw).replace("_", "-"))[:32] or "tensor"


def _check_tensor_scale(facts: dict, name: str) -> None:
    """R4/R4-M: refuse a ``--tensor`` file whose stored scale is inconsistent."""
    pre = f"tensor '{name}' "
    if "corpus_ref_long_edge" not in facts:
        raise ValueError(f"{pre}has no corpus_ref_long_edge; a --tensor file must store it {_HINT}")
    def _f64(k):
        try:
            return np.asarray(facts[k], np.float64)
        except (KeyError, TypeError, ValueError):
            return np.empty(0)
    miss = [k for k in ("efl_mm", "pixel_pitch_um") if (np.size(facts.get(k, ())) if k == "efl_mm" else _f64(k).size) == 0]
    if miss:
        raise ValueError(f"{pre}has no {', '.join(miss)}; a --tensor file must store efl_mm and pixel_pitch_um {_HINT}")
    arr = np.asarray(facts["efl_mm"])
    try:
        e = float(arr.reshape(-1)[0]) if arr.size == 1 else math.nan
    except (TypeError, ValueError):
        e = math.nan
    if not (math.isfinite(e) and e > 0):
        raise ValueError(f"{pre}has an invalid efl_mm {e:g}")
    c = int(facts["corpus_ref_long_edge"])
    exp = e * 1000 * _PITCH_FACTOR / c
    if not (math.isfinite(exp) and exp > 0):
        raise ValueError(f"{pre}has an invalid efl_mm {e:g}")
    for key in ("pixel_pitch_um", "front_pixel_pitch_um"):
        if key in facts:
            a = _f64(key)
            if a.size == 0:
                raise ValueError(f"{pre}has an invalid {key} {_HINT}")
            d = np.abs(a - exp)
            if not (np.max(d) / exp <= 1e-3):
                w = float(a.flat[int(np.argmax(d))])
                raise ValueError(f"{pre}scale mismatch: {key} {w:.4g} um != efl_mm {e:.4g} x 1.4422 / corpus_ref_long_edge {c} = {exp:.4g} um (rtol 1e-3); it would render at the wrong blur size")


def _shipped_id(opts, tensor_path) -> str | None:
    if opts.tensor_path is None:
        return opts.lens or _art.DEFAULT_LENS
    try:
        r = Path(tensor_path).resolve()
        return next((k for k in _art.LENS_ARTIFACTS if r == _art.default_tensor_path(k).resolve()), None)
    except (OSError, ValueError):
        return None


def load_tensor(path: str | Path) -> dict:
    """Load .npz with keys: kernels(R,D,H,W), radial_edges(R+1), defocus_ratios(D).

    P1.9.3: ``R`` and ``D`` are shape-derived from ``kernels.shape[:2]``
    and exposed in the return dict as ``"R"``/``"D"`` int keys. The
    ``radial_edges`` and ``object_distances_m`` lengths are validated
    against the derived ``(R, D)``; mismatch raises ``ValueError``.

    P1.audit Item 4 hardening:
    - ``allow_pickle=False`` (rejects pickled-object payloads from
      untrusted GUI/user sources).
    - Required-keys check up-front with a typed
      :class:`TensorValidationError`.
    - Optional ``schema_version`` key: missing ⇒ warn (preserves back-compat
      for hand-built tensors); unknown value ⇒ raise.
    - Square + odd kernel check (basis path requires odd ``kH``).
    - Finite + monotonic ``radial_edges`` and ``defocus_ratios``.
    - Positive-finite ``object_distances_m`` + ``corpus_ref_long_edge``.
    - Focus-distance compare uses ``math.isclose(rel_tol=1e-6)`` rather
      than strict ``==`` (regenerator-precision robustness).

    s35 A1 (schema v2, layout L-sep): a ``schema_version='2.0'`` file runs
    :func:`summicron.psf_model.ray_kernel.validate_v2` (every locked-spec-s35
    §2 table rule, the E10 byte-level non-copy check and every v1 rule on the
    v1 keys) and returns today's keys with today's meaning (the back view)
    plus ``schema_version``, ``front={kernels, signed_diopters,
    object_distances_m, labels, box}`` and ``signed={signed_diopters,
    focus_index, kernels_sha256, kernels_front_sha256}``. A v2 load emits no
    warning and no stdout. A v1 file returns exactly today's dict.
    """
    # P1.audit Item 4: reject pickled object arrays from untrusted sources.
    try:
        data = np.load(str(path), allow_pickle=False)
    except (EOFError, zipfile.BadZipFile) as e:
        raise TensorValidationError(
            f"load_tensor({path}): not a readable tensor .npz "
            f"({type(e).__name__}: {e}); the file is empty or truncated"
        ) from e

    # Required keys gate (P1.audit Item 4). Surface ALL missing keys at once
    # so the user sees a complete rebuild list in a single error.
    # NOTE: object_distances_m, focus_distance_m, corpus_ref_long_edge are
    # OPTIONAL on read with sensible defaults — many in-tree test fixtures
    # and intermediate (pre-downscale) tensors omit them, and the existing
    # code paths have established back-compat semantics (covered by the
    # missing-corpus-ref back-compat test). When PRESENT,
    # they are still validated for finite/monotonic/positive constraints
    # below.
    required = ("kernels", "radial_edges", "defocus_ratios")
    missing = [k for k in required if k not in data.files]
    if missing:
        raise TensorValidationError(
            f"load_tensor({path}): missing required keys {missing}; "
            f"required={list(required)}"
        )

    # schema_version: optional with one-time warning if missing; error on
    # unknown value. Preserves back-compat for tensors without the key.
    sv_str = None
    if "schema_version" in data.files:
        sv = data["schema_version"]
        sv_str = (
            sv.item().decode() if isinstance(sv.item(), bytes) else str(sv.item())
        )
        if sv_str not in _SUPPORTED_TENSOR_SCHEMAS:
            raise TensorValidationError(
                f"load_tensor({path}): unsupported schema_version={sv_str!r}; "
                f"supported={list(_SUPPORTED_TENSOR_SCHEMAS)}"
            )
    elif not _is_default_tensor(path):
        # Only foreign tensors warrant the notice.
        warnings.warn(
            f"load_tensor({path}): tensor has no `schema_version` key; "
            f"assuming legacy 1.0 layout. Future tensors should declare "
            f"schema_version='1.0'.",
            stacklevel=2,
        )

    # s35 A1 (locked-spec-s35.md §2, layout L-sep): schema 2.0 = the v1 keys
    # (byte-identical back block, all v1 rules below still run) plus a
    # separate front block with its own box. validate_v2 enforces every §2
    # table rule, the E10 byte-level non-copy check and every v1 rule on the
    # v1 keys; a valid v2 load emits no warning and no stdout. The v1 branch
    # is untouched.
    is_v2 = sv_str == "2.0"
    if is_v2:
        from summicron.psf_model.ray_kernel import _ascii_scalar, validate_v2

        # A1F (review-A1 fix 5): route every member read below through a
        # view that inflates each NpzFile member at most once — NpzFile
        # re-inflates on every access, so validate_v2 plus the result
        # assembly used to decompress kernels/kernels_front twice. _OnceNpz
        # exposes the same .files / [key] surface, so the shared v1 lines
        # keep their exact original `data[...]` form (spec §2: the v1 branch
        # stays byte-for-byte).
        data = _OnceNpz(data)
        try:
            validate_v2(data)
        except ValueError as exc:
            raise TensorValidationError(
                f"load_tensor({path}): schema_version='2.0' tensor failed "
                f"schema 2.0 validation: {exc}"
            ) from exc

    kernels = data["kernels"].astype(np.float32)
    if kernels.ndim != 4:
        raise TensorValidationError(
            f"kernels must be 4D (R, D, H, W); got shape {kernels.shape}"
        )
    R, D = int(kernels.shape[0]), int(kernels.shape[1])
    kH, kW = int(kernels.shape[2]), int(kernels.shape[3])

    # P1.9.4 L11 — kernel-array validation hardening (4 P1.9.3 xfails flip).
    # Zero-dim gate: clear ValueError before any indexing; otherwise the
    # downstream _bilinear_weights raises a cryptic IndexError("axis 0 with
    # size 0").
    if R < 1 or D < 1:
        raise TensorValidationError(
            f"kernels has zero-size R or D axis: shape={kernels.shape}"
        )
    # P1.audit Item 4: square check is a hard schema requirement (every
    # downstream path indexes kernels[r, d] as a square spatial slab).
    if kH != kW:
        raise TensorValidationError(
            f"kernels must be square; got (kH, kW)=({kH}, {kW})"
        )
    # Odd-sided check is a render-path constraint (basis path centres
    # padding); raw pre-downscale intermediate tensors are commonly
    # even-sized (e.g. 2048x2048) and load_tensor is also
    # called on those by tests + downscale tooling. Warn-only at load
    # time; the basis-kernel builder will error with a localised message
    # if it actually receives an even-sided tensor at render time.
    if kH % 2 == 0:
        import warnings as _w
        _w.warn(
            f"load_tensor({path}): kernels are even-sided ({kH}x{kW}); "
            "render basis path requires odd-sided. Likely an intermediate "
            "tensor; downscale + delta-guard install before render.",
            stacklevel=2,
        )
    # Non-finite gate: NaN/Inf would propagate silently to render() and emerge
    # as garbled output much later. Report first non-finite multi-index for
    # debug.
    if not np.all(np.isfinite(kernels)):
        bad = tuple(int(x) for x in np.argwhere(~np.isfinite(kernels))[0])
        raise TensorValidationError(
            f"kernels contains non-finite values (NaN/Inf); first at index {bad}"
        )
    # Negative-value gate: PSFs are physically non-negative. Tolerance is
    # -1e-6 (NOT strict < 0) per locked spec L11 — cubic-zoom + np.clip(0)
    # legitimately leaves ULP noise at ~1e-7 in valid post-interp tensors.
    if np.any(kernels < -1e-6):
        raise TensorValidationError(
            f"kernels contains negative values; PSFs must be non-negative. "
            f"min value = {float(kernels.min())}"
        )

    radial_edges = data["radial_edges"].astype(np.float64)
    if len(radial_edges) != R + 1:
        raise TensorValidationError(
            f"radial_edges length {len(radial_edges)} != R+1 = {R + 1} "
            f"(R derived from kernels.shape[0]={R})"
        )
    if not np.all(np.isfinite(radial_edges)):
        raise TensorValidationError("radial_edges contains non-finite values")
    if not np.all(np.diff(radial_edges) > 0):
        raise TensorValidationError("radial_edges must be strictly increasing")

    defocus_ratios = data["defocus_ratios"].astype(np.float64)
    if not np.all(np.isfinite(defocus_ratios)):
        raise TensorValidationError("defocus_ratios contains non-finite values")
    if len(defocus_ratios) >= 2 and not np.all(np.diff(defocus_ratios) > 0):
        raise TensorValidationError(
            "defocus_ratios must be strictly increasing"
        )

    # P1.audit Item 4 (NARROWED): corpus_ref_long_edge is OPTIONAL on read
    # with the established 5976 default (back-compat with the legacy
    # tensor schema). When PRESENT it is still validated for int + positive.
    if "corpus_ref_long_edge" in data.files:
        corpus_ref_raw = data["corpus_ref_long_edge"]
        try:
            corpus_ref = int(corpus_ref_raw)
        except (TypeError, ValueError) as e:
            raise TensorValidationError(
                f"corpus_ref_long_edge must be an integer; got {corpus_ref_raw!r}"
            ) from e
        if corpus_ref <= 0:
            raise TensorValidationError(
                f"corpus_ref_long_edge must be positive; got {corpus_ref}"
            )
    else:
        corpus_ref = 5976  # Established default for legacy tensors w/o key.

    # s41: a coarse-pitch build stores pitch_mult (int >= 1); absent on every
    # full-pitch file. A coarse file must also carry its own corpus_ref.
    pitch_mult = None
    if "pitch_mult" in data.files:
        _pm_raw = data["pitch_mult"]
        try:
            pitch_mult = _scale_guard.as_pitch_mult(_pm_raw)
        except ValueError as e:
            raise TensorValidationError(str(e)) from e
        if pitch_mult > 1 and "corpus_ref_long_edge" not in data.files:
            raise TensorValidationError(
                f"pitch_mult={pitch_mult} requires corpus_ref_long_edge in the file"
            )

    # P1.10.2 Cut 2: OTF-norm path removed in P1.9; the otf_norm_applied flag
    # is no longer read here. delta_guard_applied is the only safeguard.
    delta_guard_applied = (
        bool(data["delta_guard_applied"]) if "delta_guard_applied" in data.files else False
    )
    if not delta_guard_applied:
        warnings.warn(
            f"load_tensor: {path} has delta_guard_applied=False; rendering "
            "through a raw tensor without the S2 delta guard will smear "
            "center-in-focus detail. Regenerate via "
            "scripts/build_psf (the build forces the delta guard).",
            stacklevel=2,
        )

    # P1.audit Item 4 (NARROWED): object_distances_m / focus_distance_m
    # are OPTIONAL on read with sensible defaults (None). When PRESENT
    # they are still validated for shape + finite + positive + monotonic +
    # focus-consistency. Tests + intermediate pre-downscale tensors
    # commonly omit these (back-compat preserved).
    object_distances_m = None
    focus_distance_m = None
    if "object_distances_m" in data.files:
        object_distances_m = data["object_distances_m"].astype(np.float64)
        if len(object_distances_m) != D:
            raise TensorValidationError(
                f"object_distances_m length {len(object_distances_m)} != D = {D} "
                f"(D derived from kernels.shape[1]={D})"
            )
        if not np.all(np.isfinite(object_distances_m)):
            raise TensorValidationError(
                "object_distances_m contains non-finite values"
            )
        if not np.all(object_distances_m > 0):
            raise TensorValidationError(
                "object_distances_m must be strictly positive (meters)"
            )
        if not np.all(np.diff(object_distances_m) > 0):
            raise TensorValidationError(
                "object_distances_m must be monotonically increasing"
            )

    if "focus_distance_m" in data.files:
        focus_distance_m = float(data["focus_distance_m"])
        if not (np.isfinite(focus_distance_m) and focus_distance_m > 0):
            raise TensorValidationError(
                f"focus_distance_m must be positive finite; got {focus_distance_m}"
            )
        # P1.audit Item 4: was `assert object_distances_m[0] == focus_distance_m`;
        # math.isclose tolerates ~ULP regenerator drift (a strict `==` over
        # float-cast metadata trips on bit-rotted but semantically-equal tensors).
        # Only checked when BOTH metadata pieces are present.
        if object_distances_m is not None and not math.isclose(
            float(object_distances_m[0]), focus_distance_m, rel_tol=1e-6
        ):
            raise TensorValidationError(
                f"object_distances_m[0]={object_distances_m[0]} != "
                f"focus_distance_m={focus_distance_m} (rel_tol=1e-6)"
            )

    result = {
        "kernels": kernels,
        "radial_edges": radial_edges,
        "defocus_ratios": defocus_ratios,
        "corpus_ref_long_edge": corpus_ref,
        "delta_guard_applied": delta_guard_applied,
        "object_distances_m": object_distances_m,
        "focus_distance_m": focus_distance_m,
        "R": R,
        "D": D,
    }
    if pitch_mult is not None:
        result["pitch_mult"] = pitch_mult
    if not is_v2 and "kernels_sha256" in data.files:
        from summicron.psf_model.ray_kernel import array_sha256

        if array_sha256(kernels) != str(data["kernels_sha256"]):
            raise TensorValidationError("kernels_sha256 does not match the stored kernels")
    if is_v2:
        # s35 A1 (locked-spec-s35.md §2): today's keys keep today's meaning
        # (the back view); the front block and the signed view arrive only
        # for a schema 2.0 file. Consumers test ``t.get("front") is not
        # None``. A v1 file never sees these keys (the key-set lock in
        # tests/adversarial/test_p1_9_3_adversarial.py stays green).
        result["schema_version"] = "2.0"
        result["front"] = {
            "kernels": np.ascontiguousarray(data["kernels_front"].astype(np.float32)),
            "signed_diopters": data["front_signed_diopters"].astype(np.float64),
            "object_distances_m": data["front_object_distances_m"].astype(np.float64),
            "labels": data["front_defocus_ratios"].astype(np.float64),
            "box": int(np.asarray(data["front_kernel_box"]).item()),
        }
        result["signed"] = {
            "signed_diopters": data["signed_diopters"].astype(np.float64),
            "focus_index": int(np.asarray(data["focus_index"]).item()),
            "kernels_sha256": _ascii_scalar(data["kernels_sha256"]),
            "kernels_front_sha256": _ascii_scalar(data["kernels_front_sha256"]),
        }
        # s37 B1 (DEP-2): a v3 file (retraced back grid) stores back_diopters;
        # surfacing it is the v3 test for the tent knee rule. v2 files store
        # none, so their ``signed`` key set is unchanged.
        if "back_diopters" in data.files:
            result["signed"]["back_diopters"] = data["back_diopters"].astype(np.float64)
    return result


# ---------------------------------------------------------------------------
# Bilinear kernel interpolation (S1, S2)
# ---------------------------------------------------------------------------

def _bilinear_weights(
    radial_frac: float,
    defocus_val: float,
    radial_edges: np.ndarray,
    defocus_ratios: np.ndarray,
) -> tuple[list[tuple[int, int]], list[float]]:
    """Bilinear interpolation across radial bins and defocus ratios.

    Returns 4 (r_idx, d_idx) tuples and 4 corresponding weights that sum to 1.
    Indices are clamped to [0, N-2] on both axes so the 4 corners always exist.

    Post-OTF-normalization (v2 spec §6), ``kernels[0, 0]`` is an exact
    single-pixel delta by construction and the four-corner blend is
    numerically well-behaved with the delta corner participating. The
    former S2 delta-kernel guard (nearest-non-delta fallback when
    ``d_idx == 0``) has been removed.
    """
    # Radial axis: use bin centers
    r_centers = 0.5 * (radial_edges[:-1] + radial_edges[1:])
    Nr = len(r_centers)
    Nd = len(defocus_ratios)

    # Locate lower-left cell on the radial axis
    r_lo = int(np.clip(np.searchsorted(r_centers, radial_frac) - 1, 0, Nr - 2))
    r_hi = r_lo + 1
    r_span = float(r_centers[r_hi] - r_centers[r_lo])
    if r_span < 1e-12:
        r_t = 0.0
    else:
        r_t = float(np.clip((radial_frac - r_centers[r_lo]) / r_span, 0.0, 1.0))

    # Locate lower-left cell on the defocus axis
    d_lo = int(np.clip(np.searchsorted(defocus_ratios, defocus_val) - 1, 0, Nd - 2))
    d_hi = d_lo + 1
    d_span = float(defocus_ratios[d_hi] - defocus_ratios[d_lo])
    if d_span < 1e-12:
        d_t = 0.0
    else:
        d_t = float(np.clip((defocus_val - defocus_ratios[d_lo]) / d_span, 0.0, 1.0))

    # 4 corners + bilinear weights
    indices = [
        (r_lo, d_lo),
        (r_lo, d_hi),
        (r_hi, d_lo),
        (r_hi, d_hi),
    ]
    weights = [
        (1.0 - r_t) * (1.0 - d_t),
        (1.0 - r_t) * d_t,
        r_t * (1.0 - d_t),
        r_t * d_t,
    ]

    return indices, weights


# ---------------------------------------------------------------------------
# P1.10.1: per-pixel radial-basis weight tensor
# ---------------------------------------------------------------------------

def _radial_basis_weights(
    radial_frac_map: np.ndarray,
    r_centers: np.ndarray,
) -> np.ndarray:
    """Per-pixel piecewise-linear partition-of-unity over Nr radial-bin basis indices.

    For every pixel ``(y, x)``, compute weights ``basis_w[ri, y, x]`` such that
    ``basis_w`` linearly interpolates ``radial_frac_map[y, x]`` against the
    ``r_centers`` axis. AT MOST 2 of the ``Nr`` planes are non-zero per pixel
    (the bracket of ``radial_frac`` in ``r_centers``); exactly 1 plane is 1.0
    when ``radial_frac`` lands exactly on a node. ``Σ_ri basis_w[ri, y, x] = 1``
    by construction (PoU within float32 round-off, ≤ 1e-6).

    Boundary clamp: at ``radial_frac < r_centers[0]``, full weight on
    ``ri=0``; at ``radial_frac > r_centers[-1]``, full weight on ``ri=Nr-1``.

    This is the vectorized r-axis half of ``_bilinear_weights:343-349``.
    Returns shape ``(Nr, H, W)`` float32 — **scalar collapse is a critical
    bug** (see locked-spec-P1_10_1.md § S8.3); without per-pixel dependence
    the basis blend reduces to legacy slab structure with NO ring fix.

    Parameters
    ----------
    radial_frac_map : (H, W) float32
        Per-pixel radial fraction in [0, 1+ε].
    r_centers : (Nr,) float64 / float32
        Radial bin centers, monotonically increasing.

    Returns
    -------
    basis_w : (Nr, H, W) float32
        PoU weights summing to 1 along axis 0.
    """
    rc = np.asarray(r_centers, dtype=np.float32)
    Nr = int(rc.shape[0])
    rf = np.asarray(radial_frac_map, dtype=np.float32)
    H, W = rf.shape
    if Nr <= 0:
        raise ValueError("r_centers must have length >= 1")
    if Nr == 1:
        # Degenerate: single basis bin → weight 1 everywhere.
        return np.ones((1, H, W), dtype=np.float32)

    # Locate lower bracket: ri_lo[y,x] in [0, Nr-2] such that
    # rc[ri_lo] <= rf < rc[ri_lo+1] (clamped).
    ri_lo = np.clip(
        np.searchsorted(rc, rf, side="right") - 1, 0, Nr - 2
    ).astype(np.int32)
    ri_hi = ri_lo + 1
    rc_lo = rc[ri_lo]
    rc_hi = rc[ri_hi]
    span = rc_hi - rc_lo
    span_safe = np.where(span < 1e-12, np.float32(1.0), span)
    t = np.clip((rf - rc_lo) / span_safe, 0.0, 1.0).astype(np.float32)
    # Boundary clamp: where rf < rc[0] all weight on ri=0; where rf > rc[-1]
    # all weight on ri=Nr-1. searchsorted handles this naturally:
    # rf < rc[0] → ri_lo=0, t clamped to 0 → 100% on ri=0.
    # rf >= rc[-1] → ri_lo=Nr-2, t clamped to 1 → 100% on ri=Nr-1.

    basis_w = np.zeros((Nr, H, W), dtype=np.float32)
    # Scatter (1-t) onto ri_lo plane and t onto ri_hi plane.
    yy, xx = np.indices((H, W), dtype=np.int32)
    basis_w[ri_lo, yy, xx] += (1.0 - t).astype(np.float32)
    basis_w[ri_hi, yy, xx] += t

    return basis_w


def _radial_basis_setup(radial_frac_map, r_centers):
    """C7b: the shared front half of :func:`_radial_basis_weights`: the lower
    bracket index and the interpolation fraction per pixel, with the same
    expressions as before, so a single plane can be formed without the dense
    (Nr, H, W) stack. Returns ``(ri_lo, t, Nr, H, W)``; ``ri_lo`` and ``t``
    are ``None`` for the degenerate single-bin case."""
    rc = np.asarray(r_centers, dtype=np.float32)
    Nr = int(rc.shape[0])
    rf = np.asarray(radial_frac_map, dtype=np.float32)
    H, W = rf.shape
    if Nr <= 0:
        raise ValueError("r_centers must have length >= 1")
    if Nr == 1:
        return None, None, Nr, H, W

    # Locate lower bracket: ri_lo[y,x] in [0, Nr-2] such that
    # rc[ri_lo] <= rf < rc[ri_lo+1] (clamped).
    ri_lo = np.clip(
        np.searchsorted(rc, rf, side="right") - 1, 0, Nr - 2
    ).astype(np.int32)
    rc_lo = rc[ri_lo]
    rc_hi = rc[ri_lo + 1]
    span = rc_hi - rc_lo
    del rc_hi
    span_safe = np.where(span < 1e-12, np.float32(1.0), span)
    del span
    t = np.clip((rf - rc_lo) / span_safe, 0.0, 1.0).astype(np.float32)
    # Boundary clamp: where rf < rc[0] all weight on ri=0; where rf > rc[-1]
    # all weight on ri=Nr-1. searchsorted handles this naturally:
    # rf < rc[0] → ri_lo=0, t clamped to 0 → 100% on ri=0.
    # rf >= rc[-1] → ri_lo=Nr-2, t clamped to 1 → 100% on ri=Nr-1.
    return ri_lo, t, Nr, H, W


def _radial_basis_plane(ri_lo, t, ri):
    """C7b: plane ``ri`` of :func:`_radial_basis_weights`, byte-equal to
    ``basis_w[ri]``. Each pixel carries ``(1 - t)`` on its lower bracket
    plane and ``t`` on the next one (never both on the same plane), and the
    dense version added them onto zeros, so a masked assignment gives the
    same float32 values."""
    plane = np.zeros(t.shape, dtype=np.float32)
    lo = ri_lo == ri
    plane[lo] = (1.0 - t[lo]).astype(np.float32)
    hi = ri_lo == ri - 1
    plane[hi] = t[hi]
    return plane


# ---------------------------------------------------------------------------
# P1.12 R2: depth-layered gather helpers
# ---------------------------------------------------------------------------

def compute_slab_weights(
    depth_m: np.ndarray, distance_grid: np.ndarray
) -> np.ndarray:
    """Per-pixel smoothstep partition-of-unity over D distance bins.

    For D bins at `distance_grid[d]` (monotonically increasing meters), return
    a (D, H, W) float32 tensor `slab_w` such that `Σ_d slab_w[d](x) = 1` at
    every pixel. Uses cubic smoothstep `3t² - 2t³` with support ±2·bin around
    each bin center. Endpoints clamp: slab 0 gets weight 1 for `depth < d_0`,
    slab D-1 gets weight 1 for `depth > d_{D-1}`. Finally row-normalized to
    enforce partition-of-unity exactly (handles numerical drift + edge clamp).

    See doc/plan/phase1/section12/locked-spec-R2-layered.md § "Slab weights".
    """
    depth_m = np.asarray(depth_m, dtype=np.float32)
    grid = np.asarray(distance_grid, dtype=np.float32)
    D = grid.shape[0]
    H, W = depth_m.shape

    # Build per-slab triangle-of-support [d_{d-1}, d_d, d_{d+1}, d_{d+2}] with
    # width ±2·bin (measured in grid units — effectively the distance between
    # neighboring bin centers). The smoothstep rises on [d_{d-1}, d_d] and
    # falls on [d_{d+1}, d_{d+2}] so neighbor bins overlap ~50%.
    slab_w = np.zeros((D, H, W), dtype=np.float32)
    for d in range(D):
        # Left foot: d_{d-1} (clamped to d_0 if d==0).
        left_foot = grid[d - 1] if d > 0 else grid[0]
        left_peak = grid[d]
        # Right peak: d_{d+1}; right foot: d_{d+2}.
        right_peak = grid[d + 1] if d + 1 < D else grid[-1]
        right_foot = grid[d + 2] if d + 2 < D else grid[-1]

        w_slab = np.zeros((H, W), dtype=np.float32)
        # Rising edge: smoothstep on [left_foot, left_peak]
        if left_peak > left_foot:
            mask_rise = (depth_m >= left_foot) & (depth_m < left_peak)
            t = (depth_m - left_foot) / (left_peak - left_foot)
            t = np.clip(t, 0.0, 1.0).astype(np.float32)
            w_slab = np.where(mask_rise, t * t * (3.0 - 2.0 * t), w_slab)
        # Flat peak: [left_peak, right_peak]
        mask_peak = (depth_m >= left_peak) & (depth_m <= right_peak)
        w_slab = np.where(mask_peak, np.float32(1.0), w_slab)
        # Falling edge: smoothstep on [right_peak, right_foot]
        if right_foot > right_peak:
            mask_fall = (depth_m > right_peak) & (depth_m <= right_foot)
            t = (depth_m - right_peak) / (right_foot - right_peak)
            t = np.clip(t, 0.0, 1.0).astype(np.float32)
            w_slab = np.where(mask_fall, (1.0 - t) * (1.0 - t) * (3.0 - 2.0 * (1.0 - t)), w_slab)

        # Endpoint clamp: first/last bins fully cover out-of-range extrapolations.
        if d == 0:
            w_slab = np.where(depth_m < grid[0], np.float32(1.0), w_slab)
        if d == D - 1:
            w_slab = np.where(depth_m > grid[-1], np.float32(1.0), w_slab)

        slab_w[d] = w_slab

    # Row-normalize so Σ_d slab_w[d](x) = 1 exactly (G5 gate).
    wsum = slab_w.sum(axis=0)
    wsum = np.maximum(wsum, 1e-12)
    # R-native-mem item 2 (in-place normalise) was REVERTED by its own keep rule:
    # the 2048 tracemalloc ablation measured an in-call peak drop of 9P
    # (113 MB), not the >= 2*D*P - 1 MiB (276 MB) the spec requires, because
    # rebinding ``slab_w`` already frees the input before the ``astype`` copy.
    # See doc/plan/phase2/section17_native-memory/coder-mem-report.md.
    slab_w = slab_w / wsum[None, :, :]
    return slab_w.astype(np.float32)


def compute_slab_weights_tent(
    depth_m: np.ndarray, distance_grid: np.ndarray
) -> np.ndarray:
    """s37 B1 (locked-spec-s37-blend.md §2.1): per-pixel linear hats in
    DIOPTERS behind the focus, over the D traced nodes.

    Nodes ``n[k] = 1/od[0] - 1/od[k]`` (``n[0] = 0``); pixel coordinate
    ``x = clip(1/od[0] - 1/max(z, 1e-6), 0, n[D-1])`` (no abs: the fold
    happens upstream). Row k rises linearly on ``[n[k-1], n[k]]`` and falls on
    ``[n[k], n[k+1]]``; row 0 has no rise, row D-1 no fall (so it is 1 for
    ``x >= n[D-1]``). The rows sum to 1 by construction (no normalisation),
    at most two are nonzero per pixel. All maths in float64, each row cast to
    float32 last. NaN depth gives all-zero rows (as the legacy function);
    z below od[0] (0, negative, -inf) gives the delta, +inf the far node.
    Returns ``(D, H, W)`` float32.
    """
    z = np.asarray(depth_m)
    od = np.asarray(distance_grid, dtype=np.float64)
    D = od.shape[0]
    H, W = z.shape
    n = 1.0 / od[0] - 1.0 / od
    x = z.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        np.maximum(x, 1e-6, out=x)
        np.reciprocal(x, out=x)
        np.subtract(1.0 / od[0], x, out=x)
        np.clip(x, 0.0, n[-1], out=x)
    bad = ~np.isfinite(x)
    slab_w = np.empty((D, H, W), dtype=np.float32)
    for k in range(D):
        with np.errstate(invalid="ignore"):
            w = None
            if k > 0:
                w = x - n[k - 1]
                w /= n[k] - n[k - 1]
            if k < D - 1:
                fall = n[k + 1] - x
                fall /= n[k + 1] - n[k]
                if w is None:
                    w = fall
                else:
                    np.minimum(w, fall, out=w)
                    del fall
            np.clip(w, 0.0, 1.0, out=w)
        w[bad] = 0.0
        slab_w[k] = w
        del w
    return slab_w


def _tent_knee_alpha(x, knee):
    """cos^2 identity-snap alpha from a diopter offset ``x`` and a diopter
    ``knee`` (float64 maths, float32 result)."""
    return (np.cos(0.5 * np.pi * np.minimum(x / knee, 1.0)) ** 2).astype(np.float32)


def _tent_knees(tensor: dict, od_back, od_front_with_focus=None):
    """The back and front identity-snap knees in diopters under tent
    (R10.2 / R11.5 / DEP-2). Read from the tensor dict alone: a dict whose
    ``signed`` entry holds ``back_diopters`` (a v3 file) uses its first traced
    node on each side; anything else uses ``D_KNEE_DIOPTERS_V12``."""
    sg = tensor.get("signed")
    if not (isinstance(sg, dict) and "back_diopters" in sg):
        return D_KNEE_DIOPTERS_V12, D_KNEE_DIOPTERS_V12
    od_b = np.asarray(od_back, dtype=np.float64)
    knee_b = float(1.0 / od_b[0] - 1.0 / od_b[1])
    knee_f = knee_b
    if od_front_with_focus is not None:
        od_f = np.asarray(od_front_with_focus, dtype=np.float64)
        knee_f = float(1.0 / od_f[1] - 1.0 / od_f[0])
    return knee_b, knee_f


N_ANG = 8
N_ANG_BLEND = 64     # s44 (wedge_blend="linear")


# s44: a wedge map is int32 (legacy: the wedge a pixel is in, of N_ANG) or
# float32 (wedge_blend="linear": the pixel's angular position in [0, N_ANG_BLEND),
# integers at wedge centres). The dtype carries the mode through every gather.

def _wedge_count(wedge_map) -> int:
    return N_ANG_BLEND if wedge_map.dtype.kind == "f" else N_ANG


def _angle_weight(wedge_map, a):
    """Weight of wedge ``a`` (a number or an array) at each pixel, float32:
    the indicator in legacy mode; in a float map a linear hat over the two
    neighbouring wedges, wrapping from the last to the first."""
    if wedge_map.dtype.kind != "f":
        return (wedge_map == a).astype(np.float32)
    d = np.asarray(wedge_map - np.asarray(a, np.float32))
    np.abs(d, out=d)
    np.minimum(d, np.float32(N_ANG_BLEND) - d, out=d)
    np.subtract(np.float32(1), d, out=d)
    return np.maximum(d, np.float32(0), out=d)


def _strict_delta_raw(k) -> bool:
    """s37 B2: True iff ``k`` is exactly one nonzero, finite and > 0, at
    (kH//2, kW//2) (the predicate the builder's S2 branch applies)."""
    k = np.asarray(k)
    kH, kW = k.shape[-2], k.shape[-1]
    nz = np.argwhere(k != 0)
    return bool(
        len(nz) == 1
        and int(nz[0][0]) == kH // 2
        and int(nz[0][1]) == kW // 2
        and np.isfinite(k[kH // 2, kW // 2])
        and k[kH // 2, kW // 2] > 0
    )


def _basis_is_delta(kernels, ri, d_idx, kernel_base, box_parity) -> bool:
    """s37 B2: the one is_delta definition. Legacy: the content test on the
    built kernel. Odd: only node 0 of the bank whose raw kernel is a strict
    centred delta (scale independent; reads the raw bank, never the zoom)."""
    if box_parity == "odd":
        return int(d_idx) == 0 and _strict_delta_raw(kernels[int(ri), 0])
    return bool(kernel_base.max() > 0.5 * kernel_base.sum())


def _build_basis_kernel(
    ri, d_center_or_idx, use_idx, defocus_ratios, kernels,
    kH, kW, pix_scale, scaled_ksize,
    *, box_parity: str = "legacy",
):
    """Build the (kH, kW) raw-tensor kernel for a single radial-basis index ri.

    Input is a fixed `ri` (basis index into the raw R=12 tensor), output is
    one kernel; the per-pixel blend happens later inside the basis scatter
    functions (`_scatter_one_slab_fixed_d_basis`)
    via `_radial_basis_weights[ri, y, x]`.

    D-axis stance: D-axis remains 2-tap bilinear at the same scalar
    `d_center` as legacy. Per-pixel D-axis blend is OUT OF SCOPE for P1.10.1
    (preserves the R-cubic / D-linear interp scheme). Layered path pins one `d_idx` per
    slab via `use_idx=True`.

    Tail (pix_scale zoom + L1 renorm) preserves per-kernel L1
    semantics. P1.10.4 C3: slab counterpart deleted; basis is the only
    kernel-build path.
    """
    if use_idx:
        # Layered path: pin a single D-index, no D-axis blend.
        kernel_base = kernels[int(ri), int(d_center_or_idx)].astype(np.float32)
    else:
        # Legacy path: 2-tap D-bilinear at scalar d_center.
        Nd = len(defocus_ratios)
        d_lo = int(np.clip(
            np.searchsorted(defocus_ratios, float(d_center_or_idx)) - 1, 0, Nd - 2
        ))
        d_hi = d_lo + 1
        d_span = float(defocus_ratios[d_hi] - defocus_ratios[d_lo])
        d_t = 0.0 if d_span < 1e-12 else float(
            np.clip((float(d_center_or_idx) - defocus_ratios[d_lo]) / d_span, 0.0, 1.0)
        )
        kernel_base = (
            (1.0 - d_t) * kernels[int(ri), d_lo]
            + d_t * kernels[int(ri), d_hi]
        ).astype(np.float32)

    # --- Tail: zoom + L1 renorm. ---
    # Q-b R-infocus-delta: the S2 d0 delta survives cubic ndimage_zoom as a
    # sub-pixel-offset blob (zoom grid is not centre-aligned). A STRICT delta
    # (exactly one nonzero, at (kH//2, kW//2)) maps to an
    # exact centred delta at the scaled size. Off-centre deltas and blended
    # (d_t > 0) kernels fall through to the ordinary zoom.
    # d>=1 centring → B4 / R-highlight-guard (cubic misfires as is_delta on
    # 52-64/132 slices; area resample loses ~70% bright energy; Q-b R1/R2).
    if pix_scale < 0.95:
        nz = np.argwhere(kernel_base != 0)
        if (
            len(nz) == 1
            and int(nz[0][0]) == kH // 2
            and int(nz[0][1]) == kW // 2
            and np.isfinite(kernel_base[kH // 2, kW // 2])
            and kernel_base[kH // 2, kW // 2] > 0
        ):
            return _make_delta(scaled_ksize)

    if pix_scale < 0.95 and box_parity == "odd":
        # s37 B2 (R7, Q-C1 trans): an even zoomed side Z = round(N*ps) gets
        # K = Z + 1 through ONE affine resample (no pad, no second
        # interpolation), so the kernel centre stays on the pixel centre.
        # Odd Z keeps the legacy path below byte for byte.
        Zs = int(round(kH * pix_scale))
        if Zs == 0:
            # R16.1 / DEP-16: the whole kernel zooms to a sub-pixel size
            # while scaled_ksize is floored at 3. Legacy centres the single
            # zoomed pixel (L1 = 1) in the 3x3 box; do the same.
            return _make_delta(int(scaled_ksize))
        if Zs % 2 == 0:
            if kH != kW:
                raise ValueError(
                    f"box_parity='odd' needs a square kernel, got {kH}x{kW}"
                )
            Ks = Zs + 1
            if Ks != int(scaled_ksize):
                raise ValueError(
                    f"box_parity='odd': K={Ks} != scaled_ksize={scaled_ksize}"
                )
            pre_zoom_l1 = float(kernel_base.sum())
            s_ = (Zs - 1) / (kH - 1)
            ci = (kH - 1) / 2.0
            co = (Ks - 1) / 2.0
            out = ndimage_affine_transform(
                kernel_base, [1.0 / s_, 1.0 / s_], offset=ci - co / s_,
                output_shape=(Ks, Ks), order=3, mode="constant", cval=0.0,
            ).astype(np.float32)
            out = np.maximum(out, 0.0)
            ksum = out.sum()
            if ksum > 1e-10:
                out /= ksum
            else:
                out = np.zeros((Ks, Ks), dtype=np.float32)
                out[Ks // 2, Ks // 2] = pre_zoom_l1
            return out

    if pix_scale < 0.95:
        pre_zoom_l1 = float(kernel_base.sum())
        kernel_base = ndimage_zoom(kernel_base, pix_scale, order=3).astype(np.float32)
        zh, zw = kernel_base.shape
        if zh != scaled_ksize or zw != scaled_ksize:
            tmp = np.zeros((scaled_ksize, scaled_ksize), dtype=np.float32)
            cy, cx = zh // 2, zw // 2
            sy = max(0, cy - scaled_ksize // 2)
            sx = max(0, cx - scaled_ksize // 2)
            ey = min(zh, sy + scaled_ksize)
            ex = min(zw, sx + scaled_ksize)
            dy = (scaled_ksize - (ey - sy)) // 2
            dx = (scaled_ksize - (ex - sx)) // 2
            tmp[dy:dy + (ey - sy), dx:dx + (ex - sx)] = kernel_base[sy:ey, sx:ex]
            kernel_base = tmp
        kernel_base = np.maximum(kernel_base, 0.0)
        ksum = kernel_base.sum()
        if ksum > 1e-10:
            kernel_base /= ksum
        else:
            kernel_base = np.zeros((scaled_ksize, scaled_ksize), dtype=np.float32)
            kernel_base[scaled_ksize // 2, scaled_ksize // 2] = pre_zoom_l1

    return kernel_base


def _build_image_fft_state(
    img_padded: np.ndarray,
    img_diffuse_padded: np.ndarray,
    img_bright_padded: np.ndarray,
    kernel_size: int,
) -> dict:
    """R-perf-1 I3: hoist per-channel image rfft2 to once-per-render.

    The slab/legacy scatter loops call ``fftconvolve(img, kernel,
    mode="same")`` ~ ``D × Nr × (1 + 2 × N_ANG)`` times per render. The
    image side of every one of those FFTs is identical — only the
    kernel changes. Pre-computing ``rfft2(img)`` once per channel
    (3 channels × 3 buffers = 9 complex64 spectra ≈ 36 MB at 2048²)
    saves ~2/3 of the FFT work, since each call now needs only the
    kernel FFT + multiply + inverse.

    The returned bundle stores:

    * ``fshape``: the next-fast-len FFT shape (matches scipy's internal
      ``fftconvolve`` choice so per-call output is bit-identical to
      ``fftconvolve(..., mode="same")`` modulo float-reduction order).
    * ``full_shape``: linear-conv shape (img + kernel - 1).
    * ``slice_y, slice_x``: ``mode="same"`` crop slices.
    * ``img_F, img_diffuse_F, img_bright_F``: per-channel rfft2
      spectra of shape ``(3, fshape[0], fshape[1] // 2 + 1)``.

    Skeptic concern #3 carve-out: the ``is_delta`` branch inside
    ``_apply_kernel`` does NOT use the hoisted image FFTs (it short-
    circuits to a mask-modulated identity copy via the dedicated
    ``img_F`` only). Measured ``is_delta`` fraction of the legacy
    resampled kernels on the canonical bench is 8/132 ``(d, ri)`` pairs
    at downres 512 — but those are d=1 slices, NOT the d0 delta (at 2048
    the legacy d0 delta is smeared off-centre and is not ``is_delta``;
    see Q-b R-infocus-delta). The 1.7× hoist
    multiplier holds.
    """
    H_pad, W_pad = img_padded.shape[:2]
    geo = _fft_geometry(H_pad, W_pad, kernel_size, padded=True)
    full_h, full_w = geo["full_shape"]
    fshape = geo["fshape"]
    # mode="same" crop: scipy's _apply_conv_mode picks centered slices
    # `(full_h - H_pad) // 2 : (full_h - H_pad) // 2 + H_pad`. Since
    # full_h = H_pad + k - 1, that resolves to `(k-1)//2 : (k-1)//2+H_pad`.
    sy = (int(kernel_size) - 1) // 2
    sx = (int(kernel_size) - 1) // 2
    slice_y = slice(sy, sy + H_pad)
    slice_x = slice(sx, sx + W_pad)

    def _per_channel_F(arr: np.ndarray) -> np.ndarray:
        # arr: (H_pad, W_pad, 3) float32. Produce (3, fshape[0], fshape[1]//2+1)
        # complex64. scipy's rfftn promotes float32→complex64 by default.
        return np.stack(
            [sp_fft.rfft2(arr[:, :, c], s=fshape) for c in range(3)],
            axis=0,
        )

    img_F = _per_channel_F(img_padded)
    return {
        "fshape": fshape,
        "full_shape": (full_h, full_w),
        "slice_y": slice_y,
        "slice_x": slice_x,
        "img_F": img_F,
        # the edge layers pass one buffer for both: one set of spectra
        "img_diffuse_F": (img_F if img_diffuse_padded is img_padded
                          else _per_channel_F(img_diffuse_padded)),
        "img_bright_F": _per_channel_F(img_bright_padded),
    }


# S33 WP2: staged FFTs. Enabled only on the one build the byte-equality proof
# covers; everywhere else today's rfft2/irfft2 run (byte-identical by definition).
_STAGED_FFT = (
    scipy.__version__ == "1.17.1"
    and platform.machine() == "arm64"
    and sys.platform == "darwin"
)


def _kernel_rfft2_staged(k: np.ndarray, fshape) -> np.ndarray:
    """``sp_fft.rfft2(k, s=fshape)`` computed as a row rfft over the kernel's
    own rows (the rest are exact zeros) followed by the column fft."""
    n0, n1 = int(fshape[0]), int(fshape[1])
    spec = np.zeros((n0, n1 // 2 + 1), dtype=np.complex64)
    spec[: k.shape[0]] = sp_fft.rfft(k, n=n1, axis=1)
    return sp_fft.fft(spec, axis=0)


def _irfft2_rows(X: np.ndarray, fshape, r0: int, r1: int) -> np.ndarray:
    """Rows ``r0:r1`` of ``sp_fft.irfft2(X, s=fshape)``: full column ifft
    (unscaled), then the row irfft on the requested rows only."""
    n0, n1 = int(fshape[0]), int(fshape[1])
    y = sp_fft.ifft(X, axis=0, norm="forward")
    rows = sp_fft.irfft(y[r0:r1], n=n1, axis=1, norm="forward")
    return rows * np.float32(1.0 / (n0 * n1))


def _fftconvolve_hoisted(
    img_F_c: np.ndarray, kernel: np.ndarray, fshape, slice_y, slice_x
) -> np.ndarray:
    """``fftconvolve(img_padded[:,:,c], kernel, mode="same")`` with the
    image-side FFT pre-computed.

    Returns a ``(H_pad, W_pad)`` float32 array equal to
    ``fftconvolve(img_padded[:,:,c], kernel, mode="same")`` modulo
    float-reduction-order (≤1 LSB drift on the canonical-bench JPG;
    the ≤1 uint8 contract from
    ``tests/unit/test_back_compat_canonical.py`` is the gate).
    """
    if _STAGED_FFT:
        ker_F = _kernel_rfft2_staged(kernel, fshape)
        full = _irfft2_rows(img_F_c * ker_F, fshape, slice_y.start, slice_y.stop)
        return full[:, slice_x].astype(np.float32, copy=False)
    ker_F = sp_fft.rfft2(kernel, s=fshape)
    full = sp_fft.irfft2(img_F_c * ker_F, s=fshape)
    return full[slice_y, slice_x].astype(np.float32, copy=False)


def _support_bbox(wt: np.ndarray, support: np.ndarray):
    """S33 WP1: bbox ``(y0, y1, x0, x1)`` of ``(wt > 0) & support``, or None
    when that set is empty (the unit adds only +0/-0 where it matters)."""
    m = (wt > 0) & support
    rows = m.any(axis=1)
    if not rows.any():
        return None
    cols = m.any(axis=0)
    y0 = int(rows.argmax())
    y1 = int(rows.shape[0] - rows[::-1].argmax())
    x0 = int(cols.argmax())
    x1 = int(cols.shape[0] - cols[::-1].argmax())
    return y0, y1, x0, x1


def _apply_kernel(
    kernel_base, w, img_padded, img_diffuse_padded, img_bright_padded,
    wedge_idx, pad, H, W,
    output, output_bright, weight_sum, delta_weight_sum,
    *,
    fft_state: dict | None = None,
    bright_stamp_gain: float | None = None,
    slab_support: np.ndarray | None = None,
    delta_flag: bool | None = None,
):
    """Apply kernel_base via the is_delta/angular-scatter body.

    S33 WP1: ``slab_support`` (keyword-only, default None = today's
    arithmetic) is the boolean ``(H, W)`` mask ``slab_w[d] != 0`` of the
    current slab. On the hoisted path a unit whose ``(w_ang > 0) & support``
    is empty skips all FFT work, and a unit with support restricts the
    mask/accumulate to the bbox of that set. Weight sums are still added over
    the full ``w`` / ``w_ang`` so the gather's 5-tuple stays byte-equal; only
    per-slab ``out_d``/``out_b_d`` at ``sw_d == 0`` pixels differ, and those
    are multiplied by ``mix = 0`` and never read by holes-fill. The
    ``fft_state=None`` legacy branch ignores it.

    S22 S1: ``bright_stamp_gain`` selects the bright-pass stamp (None = peak
    stamp, today's arithmetic; a float = L1 stamp ``rotated * gain``).

    P1.10.4 C3: now exclusively serves the basis scatter paths
    (`_scatter_one_slab_fixed_d_basis`).
    Renamed in C3a from `_apply_slab_kernel` to `_apply_kernel` (slab path
    fully removed; the "slab" qualifier is no longer meaningful).

    R-perf-1 I3: when ``fft_state`` is supplied, the per-channel
    convolutions route through ``_fftconvolve_hoisted`` (pre-computed
    image rfft2s) instead of ``scipy.signal.fftconvolve``. ``fft_state
    is None`` falls back to the original ``fftconvolve`` path bit-for-
    bit (preserves any direct caller that does not have a hoisted
    bundle handy — currently only synthetic adversarial harnesses).
    """
    is_delta = kernel_base.max() > 0.5 * kernel_base.sum()
    if delta_flag is not None:
        is_delta = bool(delta_flag)
    if fft_state is None:
        # Legacy path retained for direct unit-test entry points and any
        # caller that does not pre-compute the FFT bundle.
        if is_delta:
            if w.max() < 0.01:
                return
            for c in range(3):
                conv = fftconvolve(img_padded[:, :, c], kernel_base, mode="same").astype(np.float32)
                output[:, :, c] += w * conv[pad:pad + H, pad:pad + W]
            weight_sum += w
            delta_weight_sum += w
        else:
            na = _wedge_count(wedge_idx)
            for a in range(na):
                w_ang = (w * _angle_weight(wedge_idx, a)).astype(np.float32)
                if w_ang.max() < 0.01:
                    continue
                if na == N_ANG:
                    theta_a = (a + 0.5) * (2 * np.pi / N_ANG) - np.pi
                else:    # s44: the blended wedges
                    theta_a = (a + 0.5) * (2 * np.pi / na) - np.pi
                rot_deg = -(theta_a * 180.0 / np.pi + 90.0)
                rotated = ndimage_rotate(kernel_base, rot_deg, reshape=False, order=1)
                rotated = np.maximum(rotated, 0.0)
                rotated /= rotated.sum() + 1e-12
                rotated_bright = _bright_stamp(rotated, bright_stamp_gain)
                for c in range(3):
                    conv_d = fftconvolve(
                        img_diffuse_padded[:, :, c], rotated, mode="same"
                    ).astype(np.float32)
                    output[:, :, c] += w_ang * conv_d[pad:pad + H, pad:pad + W]
                    conv_b = fftconvolve(
                        img_bright_padded[:, :, c], rotated_bright, mode="same"
                    ).astype(np.float32)
                    output_bright[:, :, c] += w_ang * conv_b[pad:pad + H, pad:pad + W]
                weight_sum += w_ang
        return

    # R-perf-1 I3 hoisted path.
    fshape = fft_state["fshape"]
    sy = fft_state["slice_y"]
    sx = fft_state["slice_x"]
    img_F = fft_state["img_F"]
    img_diffuse_F = fft_state["img_diffuse_F"]
    img_bright_F = fft_state["img_bright_F"]
    if is_delta:
        if w.max() < 0.01:
            return
        # is_delta carve-out (Skeptic #3): hoist applies — we still reuse
        # the pre-computed `img_F` per channel, so even the 6 % delta
        # branch benefits from one fewer FFT per channel.
        bb = None
        if slab_support is not None:
            bb = _support_bbox(w, slab_support)
            if bb is None:
                weight_sum += w
                delta_weight_sum += w
                return
        for c in range(3):
            conv = _fftconvolve_hoisted(img_F[c], kernel_base, fshape, sy, sx)
            if bb is None:
                output[:, :, c] += w * conv[pad:pad + H, pad:pad + W]
            else:
                y0, y1, x0, x1 = bb
                output[y0:y1, x0:x1, c] += w[y0:y1, x0:x1] * conv[
                    pad + y0:pad + y1, pad + x0:pad + x1
                ]
        weight_sum += w
        delta_weight_sum += w
    else:
        na = _wedge_count(wedge_idx)
        for a in range(na):
            w_ang = (w * _angle_weight(wedge_idx, a)).astype(np.float32)
            if w_ang.max() < 0.01:
                continue
            bb = None
            if slab_support is not None:
                bb = _support_bbox(w_ang, slab_support)
                if bb is None:
                    weight_sum += w_ang
                    continue
            if na == N_ANG:
                theta_a = (a + 0.5) * (2 * np.pi / N_ANG) - np.pi
            else:    # s44: the blended wedges
                theta_a = (a + 0.5) * (2 * np.pi / na) - np.pi
            rot_deg = -(theta_a * 180.0 / np.pi + 90.0)
            rotated = ndimage_rotate(kernel_base, rot_deg, reshape=False, order=1)
            rotated = np.maximum(rotated, 0.0)
            rotated /= rotated.sum() + 1e-12
            rotated_bright = _bright_stamp(rotated, bright_stamp_gain)
            # rotated_bright differs from rotated (stamp), so two rfft2s.
            if _STAGED_FFT:
                # S33 WP2: staged FFTs; inverse on the needed rows only.
                ker_diffuse_F = _kernel_rfft2_staged(rotated, fshape)
                ker_bright_F = _kernel_rfft2_staged(rotated_bright, fshape)
                if bb is None:
                    ry0, ry1, rx0, rx1 = 0, H, 0, W
                    w_use = w_ang
                    out_sl = (slice(None), slice(None))
                else:
                    ry0, ry1, rx0, rx1 = bb
                    w_use = w_ang[ry0:ry1, rx0:rx1]
                    out_sl = (slice(ry0, ry1), slice(rx0, rx1))
                r0 = sy.start + pad + ry0
                cs = slice(sx.start + pad + rx0, sx.start + pad + rx1)
                for c in range(3):
                    rows_d = _irfft2_rows(
                        img_diffuse_F[c] * ker_diffuse_F, fshape, r0, r0 + (ry1 - ry0)
                    )
                    output[out_sl + (c,)] += w_use * rows_d[:, cs].astype(
                        np.float32, copy=False
                    )
                    rows_b = _irfft2_rows(
                        img_bright_F[c] * ker_bright_F, fshape, r0, r0 + (ry1 - ry0)
                    )
                    output_bright[out_sl + (c,)] += w_use * rows_b[:, cs].astype(
                        np.float32, copy=False
                    )
                weight_sum += w_ang
                continue
            ker_diffuse_F = sp_fft.rfft2(rotated, s=fshape)
            ker_bright_F = sp_fft.rfft2(rotated_bright, s=fshape)
            if bb is None:
                for c in range(3):
                    conv_d_full = sp_fft.irfft2(
                        img_diffuse_F[c] * ker_diffuse_F, s=fshape
                    )
                    output[:, :, c] += w_ang * conv_d_full[sy, sx][
                        pad:pad + H, pad:pad + W
                    ].astype(np.float32, copy=False)
                    conv_b_full = sp_fft.irfft2(
                        img_bright_F[c] * ker_bright_F, s=fshape
                    )
                    output_bright[:, :, c] += w_ang * conv_b_full[sy, sx][
                        pad:pad + H, pad:pad + W
                    ].astype(np.float32, copy=False)
            else:
                y0, y1, x0, x1 = bb
                w_bb = w_ang[y0:y1, x0:x1]
                for c in range(3):
                    conv_d_full = sp_fft.irfft2(
                        img_diffuse_F[c] * ker_diffuse_F, s=fshape
                    )
                    output[y0:y1, x0:x1, c] += w_bb * conv_d_full[sy, sx][
                        pad + y0:pad + y1, pad + x0:pad + x1
                    ].astype(np.float32, copy=False)
                    conv_b_full = sp_fft.irfft2(
                        img_bright_F[c] * ker_bright_F, s=fshape
                    )
                    output_bright[y0:y1, x0:x1, c] += w_bb * conv_b_full[sy, sx][
                        pad + y0:pad + y1, pad + x0:pad + x1
                    ].astype(np.float32, copy=False)
            weight_sum += w_ang


def _build_basis_crops(radial_frac_map, r_centers, wedge_idx):
    """S33 WP3: radial basis as per-(ri, wedge) crops (never the dense array).

    Returns ``crops[ri]`` = list of ``(y0, y1, x0, x1, crop)`` where ``crop``
    is the region of ``_radial_basis_weights(...)[ri]`` (byte-equal) inside
    the bbox of ``(basis[ri] > 0) & (wedge_idx == a)``. basis >= 0 and is
    zero outside the union of the crops of its ``ri`` (every pixel has a
    wedge), so pasting the crops into zeros reproduces ``basis_w[ri]``.
    """
    Nr = int(len(r_centers))
    # C7b: one plane at a time (``_radial_basis_plane`` is byte-equal to
    # ``_radial_basis_weights(...)[ri]``); the dense (Nr, H, W) stack and its
    # ~10 plane temporaries (about 2 GiB at native) are never built.
    ri_lo, t_f, _nr, _h, _w = _radial_basis_setup(radial_frac_map, r_centers)
    crops = []
    for ri in range(Nr):
        if ri_lo is None:
            basis_ri = np.ones((_h, _w), dtype=np.float32)
        else:
            basis_ri = _radial_basis_plane(ri_lo, t_f, ri)
        pos = basis_ri > 0
        lst = []
        for a in range(_wedge_count(wedge_idx)):
            m = pos & (_angle_weight(wedge_idx, a) > 0)
            rows = np.flatnonzero(m.any(axis=1))
            if rows.size == 0:
                continue
            cols = np.flatnonzero(m.any(axis=0))
            y0, y1 = int(rows[0]), int(rows[-1]) + 1
            x0, x1 = int(cols[0]), int(cols[-1]) + 1
            lst.append((y0, y1, x0, x1, basis_ri[y0:y1, x0:x1].copy()))
        crops.append(lst)
        del pos, basis_ri
    return crops


def _scatter_one_slab_fixed_d_basis(
    d_idx, img_diffuse_pad, img_bright_pad, img_full_pad,
    kernels, defocus_ratios,
    radial_frac_map, r_centers, wedge_idx,
    kH, kW, pad, pix_scale, scaled_ksize,
    H, W,
    output, output_bright, weight_sum, delta_weight_sum,
    cancel: threading.Event | None = None,
    *,
    fft_state: dict | None = None,
    bright_stamp_gain: float | None = None,
    slab_support: np.ndarray | None = None,
    basis_crops=None,
    box_parity: str = "legacy",
):
    """P1.10.1 per-pixel radial-basis scatter — layered (fixed-D) path.

    Iterates raw-tensor radial-basis indices `ri ∈ [0, Nr)` with per-pixel
    weights `basis_w[ri, y, x]`. P1.10.4 C3: slab counterpart deleted; this
    is the sole layered fixed-D scatter path.

    P1.audit Item 3: ``cancel`` is an optional cooperative cancellation
    event polled at each radial-bin iteration. When set, raises
    :class:`summicron.render.api.CancelledError`.
    """
    from summicron.render.api import CancelledError

    Nr = int(len(r_centers))
    # S33 WP3: ``basis_crops`` (from _build_basis_crops) replaces the
    # per-slab dense build; None builds as today.
    basis_w = (
        None if basis_crops is not None
        else _radial_basis_weights(radial_frac_map, r_centers)  # (Nr, H, W)
    )
    for ri in range(Nr):
        if cancel is not None and cancel.is_set():
            raise CancelledError(
                f"render cancelled inside slab {d_idx}, "
                f"radial bin {ri}/{Nr}"
            )
        if basis_crops is None:
            w = basis_w[ri].astype(np.float32)
        else:
            w = np.zeros((H, W), dtype=np.float32)
            for (cy0, cy1, cx0, cx1, crop) in basis_crops[ri]:
                w[cy0:cy1, cx0:cx1] = crop
        if w.max() < 0.01:
            continue
        _odd = {"box_parity": box_parity} if box_parity != "legacy" else {}
        kernel_base = _build_basis_kernel(
            ri, d_idx, True, defocus_ratios, kernels,
            kH, kW, pix_scale, scaled_ksize, **_odd,
        )
        _dflag = (
            {"delta_flag": _basis_is_delta(
                kernels, ri, d_idx, kernel_base, box_parity)}
            if box_parity != "legacy" else {}
        )
        _apply_kernel(
            kernel_base, w, img_full_pad, img_diffuse_pad, img_bright_pad,
            wedge_idx, pad, H, W,
            output, output_bright, weight_sum, delta_weight_sum,
            fft_state=fft_state, bright_stamp_gain=bright_stamp_gain,
            slab_support=slab_support, **_dflag,
        )
        # full-frame FFT blocks: keep the freed ones from piling up
        if _LAYER_GATHER.get() and H * W >= _LAYER_RELEASE_PIXELS:
            from summicron.render._front import _release_freed_memory

            _release_freed_memory()


# C7b: set by ``_v2b_behind`` around its REFERENCE gathers only (a ContextVar,
# not a parameter, so the gather's signature stays the one every engine
# mirrors). Default False: every other caller runs the gather as before.
_SKIP_IDLE_DONORS = contextvars.ContextVar("_skip_idle_donors", default=False)
# s42: set by ``_reference_layers_gather`` around its gathers only (the edge
# layers): no holes-fill (their weights do not sum to 1; the caller adds the
# identity part itself) and a slab is skipped only when it is all zero.
_LAYER_GATHER = contextvars.ContextVar("_layer_gather", default=False)
# From this frame size up the layer gather also releases freed memory after every
# radial bin (11.9-13.5 -> 9.3-11.1 GiB peak RSS at 24 MP; output unchanged). It
# costs about a quarter of the time at 2048 px, where memory is not tight.
_LAYER_RELEASE_PIXELS = 4_000_000


# s40: optional RSS marker hook (tests / scripts/s40 set it to a callable
# taking the marker name: "back_done", "v2b_done", "taper_done"). None by
# default: a render with no hook does nothing at a marker.
_RSS_MARK_HOOK = None


def _rss_mark(name: str) -> None:
    hook = _RSS_MARK_HOOK
    if hook is not None:
        hook(name)


def _holes_possible(slab_w) -> bool:
    """``(acc_alpha < 0.02).any()`` of the layered gather's own ascending-d
    float32 sum over the non-empty-skipped slabs (the same expression as
    ``_tile_schedule.predict_holes``, kept here so the reference path never
    imports the tiled modules)."""
    acc = np.zeros(slab_w.shape[1:], dtype=np.float32)
    for d in range(slab_w.shape[0]):
        sw_d = slab_w[d]
        if float(sw_d.max()) < _EMPTY_SKIP_THRESH:
            continue
        acc += sw_d.astype(np.float32)
    return bool((acc < 0.02).any())


def _layered_gather_diffuse(
    *,
    depth_m, slab_w, img_lin,
    img_padded, img_diffuse_padded, img_bright_padded,
    kernels, defocus_ratios, radial_frac_map, r_centers, wedge_idx,
    kH, kW, pad, pix_scale, scaled_ksize, H, W,
    fft_state, slab_batch_size, on_progress, cancel,
    emit_log=True,
    bright_stamp_gain=None,
    active_slab_cap=None,
    slab_support_skip=True,
    basis_hoist=True,
    box_parity="legacy",
    src_mask=None,
):
    """The P1.12 depth-layered-gather diffuse assembly — the LIVE OFF path.

    s40 H-a (``back_halo``, locked-spec-r9.md §1): ``src_mask`` is ``None``
    (today's code path, byte-identical) or the tensor's ``object_distances_m``
    (an array, or a dict with key ``"od"``). Then every slab ``d >= 1`` blurs
    only the sources behind ``M_d = smoothstep((dsrc / D_d - 0.4) / 0.2)``,
    ``dsrc = 1/od[0] - 1/depth_m`` (see ``_halo.coverage_combine``).

    R-occlusion-layering round-2 fix: extracted VERBATIM from the OFF
    ``else:`` (layered) block inside :func:`render` so that BOTH the OFF
    path AND ``_layered_composite`` regime-a call the *same code* (not a copy).
    The probe-round-1 post-mortem caught the round-1 bug where
    ``_layered_composite`` reimplemented only the bare ``output += out_d*mix``
    PoU sum and silently omitted the slab-batching driver, the streaming
    holes-fill (``best_d_color``/``argmin``), and the per-batch GC — so the ON
    path re-rendered the entire diffuse image differently from OFF even where
    the selector ``s≈0``. Reusing this helper makes regime-a bit-faithful to
    OFF by construction.

    This is a PURE EXTRACTION: identical float ops, identical iteration order,
    identical accumulators. The G1 pin md5 is preserved.

    Returns ``(output, output_bright, weight_sum, delta_weight_sum,
    acc_alpha)``. ``emit_log`` gates the two ``_emit`` diagnostics so the
    OFF path keeps its exact stdout (G1) while the ON regime-a call stays
    quiet (the ON branch prints its own occlusion log instead).
    """
    D_gate = slab_w.shape[0]

    output = np.zeros_like(img_lin)
    output_bright = np.zeros_like(img_lin)
    weight_sum = np.zeros((H, W), dtype=np.float32)
    delta_weight_sum = np.zeros((H, W), dtype=np.float32)

    # Porter-Duff over accumulator state.
    acc_alpha = np.zeros((H, W), dtype=np.float32)

    # R-perf-1 I1+I2: slab-batching driver + streaming holes-fill.
    if slab_batch_size is None:
        batch_size = _SLAB_BATCH_SIZE
    else:
        batch_size = int(slab_batch_size)
    if batch_size < 1:
        raise ValueError(
            f"slab_batch_size must be >= 1, got {batch_size!r}"
        )

    # C7b: with ``_SKIP_IDLE_DONORS`` set (V2b gathers only; every other caller
    # keeps the default and this function exactly as it was) the streaming
    # holes-fill state is built only when a hole is possible.
    # ``_holes_possible`` is the exact ``(acc_alpha < 0.02).any()`` of this
    # function's own ascending-d float32 sum over the non-empty slabs, so
    # with no hole the donor buffers (argmax, distance and two colour
    # planes) and the per-slab copies held for them were never read: the
    # output bytes are identical, only ~1.2 GiB of planes at native (plus
    # the batch's slab outputs) never exist.
    _layer = _LAYER_GATHER.get()
    _donors = not _layer and (
        (not _SKIP_IDLE_DONORS.get()) or _holes_possible(slab_w))
    HUGE = np.int32(D_gate * 10)
    argmax_d_full = best_d_dist = best_d_color_d = best_d_color_b = None
    if _donors:
        argmax_d_full = np.argmax(slab_w, axis=0).astype(np.int32)
        best_d_dist = np.full((H, W), HUGE, dtype=np.int32)
        best_d_color_d = np.zeros((H, W, 3), dtype=np.float32)
        best_d_color_b = np.zeros((H, W, 3), dtype=np.float32)

    effective_cap = (
        max(_MAX_ACTIVE_SLABS, D_gate // 2) if active_slab_cap is None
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
    active_count = 0
    _warned_cap = False
    from summicron.render.api import CancelledError

    # S33 WP3: radial basis built once per gather as per-(ri, wedge) crops.
    basis_crops = (
        _build_basis_crops(radial_frac_map, r_centers, wedge_idx)
        if basis_hoist else None
    )

    # s40 H-a: the padded source offsets (same reflect pad as the image) and
    # the per-slab D_d; nothing is built when src_mask is None.
    _dsrc_pad = _Dn = None
    if src_mask is not None:
        from summicron.render import _halo

        _od_h = np.asarray(
            src_mask["od"] if isinstance(src_mask, dict) else src_mask,
            dtype=np.float64,
        )
        if _od_h.shape != (D_gate,):
            raise ValueError(
                f"src_mask: object distances {_od_h.shape} != D = {D_gate}"
            )
        with np.errstate(divide="ignore", invalid="ignore"):
            _dsrc = 1.0 / _od_h[0] - 1.0 / np.asarray(depth_m, np.float64)
        _dsrc_pad = np.pad(_dsrc, pad, mode="reflect").astype(np.float32)
        _Dn = _halo.slab_depths_diopters(_od_h)
        del _dsrc

    for batch_start in range(0, D_gate, batch_size):
        batch_end = min(batch_start + batch_size, D_gate)
        batch_alpha: list[np.ndarray | None] = [None] * (batch_end - batch_start)
        batch_out_d: list[np.ndarray | None] = [None] * (batch_end - batch_start)
        batch_out_b: list[np.ndarray | None] = [None] * (batch_end - batch_start)

        for d in range(batch_start, batch_end):
            if cancel is not None and cancel.is_set():
                raise CancelledError(
                    f"render cancelled at slab {d}/{D_gate}"
                )
            if on_progress is not None:
                on_progress(f"  Slab {d + 1}/{D_gate}")
            sw_d = slab_w[d]  # (H, W)
            if (not sw_d.any() if _layer
                    else float(sw_d.max()) < _EMPTY_SKIP_THRESH):
                continue  # empty-skip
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

            wsum_d = np.zeros((H, W), dtype=np.float32)
            delta_wsum_d = np.zeros((H, W), dtype=np.float32)

            # S33 WP1: slab support mask (False reproduces the reference).
            support_d = (sw_d != 0) if slab_support_skip else None
            # s40 H-a: the slab's source mask (None = today's job: slab 0, an
            # all-ones mask, or an all-zero mask whose result is the unmasked
            # fallback exactly).
            M_pad = None
            if _dsrc_pad is not None and d >= 1:
                M_pad = _halo.mask_weights(_dsrc_pad, _Dn[d])
                if float(M_pad.min()) >= 1.0 or float(M_pad.max()) <= 0.0:
                    M_pad = None
            if M_pad is not None:
                def _halo_pass(img_f, img_d, img_b, fs, _d=d, _sup=support_d):
                    o_ = np.zeros((H, W, 3), dtype=np.float32)
                    ob_ = np.zeros((H, W, 3), dtype=np.float32)
                    ws_ = np.zeros((H, W), dtype=np.float32)
                    dws_ = np.zeros((H, W), dtype=np.float32)
                    with sp_fft.set_workers(-1):
                        _scatter_one_slab_fixed_d_basis(
                            d_idx=_d,
                            img_diffuse_pad=img_d, img_bright_pad=img_b,
                            img_full_pad=img_f,
                            kernels=kernels, defocus_ratios=defocus_ratios,
                            radial_frac_map=radial_frac_map,
                            r_centers=r_centers, wedge_idx=wedge_idx,
                            kH=kH, kW=kW, pad=pad, pix_scale=pix_scale,
                            scaled_ksize=scaled_ksize, H=H, W=W,
                            output=o_, output_bright=ob_,
                            weight_sum=ws_, delta_weight_sum=dws_,
                            cancel=cancel, fft_state=fs,
                            bright_stamp_gain=bright_stamp_gain,
                            slab_support=_sup, basis_crops=basis_crops,
                            **({"box_parity": box_parity}
                               if box_parity != "legacy" else {}),
                        )
                    wsafe_ = np.maximum(ws_, 1e-8)
                    for c_ in range(3):
                        o_[:, :, c_] /= wsafe_
                        ob_[:, :, c_] /= wsafe_
                    return o_, ob_, ws_, dws_

                M3p = M_pad[..., None]
                _im = img_padded * M3p
                _df = img_diffuse_padded * M3p
                _br = img_bright_padded * M3p
                _fs = (None if fft_state is None else _build_image_fft_state(
                    _im, _df, _br, scaled_ksize))
                o_m, ob_m, wsum_d, delta_wsum_d = _halo_pass(_im, _df, _br, _fs)
                del _im, _df, _br, _fs
                _m3 = np.repeat(M3p, 3, axis=2)
                _z3 = np.zeros_like(_m3)
                _fs = (None if fft_state is None else _build_image_fft_state(
                    _m3, _m3, _z3, scaled_ksize))
                cov_o, _cb, _w2, _dw2 = _halo_pass(_m3, _m3, _z3, _fs)
                del _m3, _z3, _fs, _cb, _w2, _dw2, M3p, M_pad
                cov_d = cov_o[..., 0].copy()
                del cov_o

                def _halo_fallback():
                    o_, ob_, _w, _dw = _halo_pass(
                        img_padded, img_diffuse_padded, img_bright_padded,
                        fft_state)
                    return o_, ob_

                out_d, out_b_d = _halo.coverage_combine(
                    o_m, ob_m, cov_d, support_d if support_d is not None
                    else (sw_d != 0), _halo_fallback)
                del o_m, ob_m, cov_d, _halo_pass, _halo_fallback
            else:
                out_d = np.zeros((H, W, 3), dtype=np.float32)
                out_b_d = np.zeros((H, W, 3), dtype=np.float32)
                with sp_fft.set_workers(-1):
                    _scatter_one_slab_fixed_d_basis(
                        d_idx=d,
                        img_diffuse_pad=img_diffuse_padded,
                        img_bright_pad=img_bright_padded,
                        img_full_pad=img_padded,
                        kernels=kernels, defocus_ratios=defocus_ratios,
                        radial_frac_map=radial_frac_map,
                        r_centers=r_centers, wedge_idx=wedge_idx,
                        kH=kH, kW=kW, pad=pad, pix_scale=pix_scale,
                        scaled_ksize=scaled_ksize,
                        H=H, W=W,
                        output=out_d, output_bright=out_b_d,
                        weight_sum=wsum_d, delta_weight_sum=delta_wsum_d,
                        cancel=cancel,
                        fft_state=fft_state,
                        bright_stamp_gain=bright_stamp_gain,
                        slab_support=support_d,
                        basis_crops=basis_crops,
                        **({"box_parity": box_parity}
                           if box_parity != "legacy" else {}),
                    )
                # Per-slab normalize by spatial-slab weight_sum (radial partition).
                wsum_d_safe = np.maximum(wsum_d, 1e-8)
                for c in range(3):
                    out_d[:, :, c] /= wsum_d_safe
                    out_b_d[:, :, c] /= wsum_d_safe
            del support_d

            # Gather weight: slab_w[d] at the output.
            alpha_d = sw_d.astype(np.float32)
            mix = alpha_d[..., None]
            output += out_d * mix
            output_bright += out_b_d * mix
            weight_sum += wsum_d
            delta_weight_sum += delta_wsum_d
            acc_alpha += alpha_d  # partition-of-unity => sums to 1 on covered pixels

            local = d - batch_start
            if _donors:
                batch_alpha[local] = alpha_d
                batch_out_d[local] = out_d
                batch_out_b[local] = out_b_d

        # I2 streaming-holes-fill: update running argmin from this batch.
        for local in range(batch_end - batch_start if _donors else 0):
            d_global = batch_start + local
            alpha_d = batch_alpha[local]
            if alpha_d is None:
                continue  # empty-skipped slab; never a valid donor.
            sw_d = slab_w[d_global]
            validity_d = sw_d > _EMPTY_SKIP_THRESH  # (H, W)
            dist_d_for_this = np.abs(
                np.int32(d_global) - argmax_d_full
            ).astype(np.int32)
            dist_masked_d = np.where(validity_d, dist_d_for_this, HUGE)
            better = dist_masked_d < best_d_dist
            if better.any():
                best_d_dist = np.where(better, dist_masked_d, best_d_dist)
                better_3 = better[..., None]
                best_d_color_d = np.where(
                    better_3, batch_out_d[local], best_d_color_d
                )
                best_d_color_b = np.where(
                    better_3, batch_out_b[local], best_d_color_b
                )

        del batch_alpha, batch_out_d, batch_out_b
        gc.collect()

    if emit_log:
        _emit(
            on_progress,
            f"  layered_gather: active_slabs={active_count}/{D_gate}, "
            f"acc_alpha mean={float(acc_alpha.mean()):.3f}, "
            f"holes={int((acc_alpha < 0.02).sum())} pixels"
        )

    # Holes-fill (I6).
    holes = acc_alpha < 0.02
    if not _layer and holes.any():
        if not _donors:
            raise RuntimeError(
                "layered_gather: hole prediction disagrees with the "
                "accumulated alpha (internal error)"
            )
        has_valid = best_d_dist < HUGE  # (H, W)
        fallback = img_lin
        valid_and_holes = (holes & has_valid)[..., None]
        output = np.where(valid_and_holes, best_d_color_d, output)
        output_bright = np.where(valid_and_holes, best_d_color_b, output_bright)
        noone_and_holes = (holes & ~has_valid)[..., None]
        output = np.where(noone_and_holes, fallback, output)
        output_bright = np.where(noone_and_holes, 0.0, output_bright)
        acc_alpha = np.where(holes & has_valid, np.float32(1.0), acc_alpha)
        acc_alpha = np.where(holes & ~has_valid, np.float32(1.0), acc_alpha)

    return output, output_bright, weight_sum, delta_weight_sum, acc_alpha


def _reference_layers_gather(
    *, img_lin, img_padded, img_diffuse_padded, img_bright_padded,
    scaled_ksize, _skip_holes, exact_empty_skip, **kw,
):
    """s42: ``_layered_gather_diffuse`` behind the edge layers' gather call.

    The layers pass premultiplied colour, plus opacity as a 4th channel, and
    no bright image (the highlight gain is already in the source). The
    reference gather takes 3 channels, so it runs once for colour and once for
    opacity, on its own full-frame spectra. Only ``[0]`` (the sum) is returned.
    """
    if not (_skip_holes and exact_empty_skip and kw["box_parity"] == "odd"
            and img_diffuse_padded is img_padded and not img_bright_padded.any()):
        raise RuntimeError("reference layer gather: unexpected arguments")
    from summicron.render._front import _release_freed_memory

    out = np.empty(img_lin.shape, np.float32)
    token = _LAYER_GATHER.set(True)
    try:
        for c0 in range(0, img_lin.shape[2], 3):
            _release_freed_memory()     # or each run's freed spectra stay resident
            img, src = img_lin[..., c0:c0 + 3], img_padded[..., c0:c0 + 3]
            n = img.shape[2]
            if n == 1:                  # opacity, three times over
                img, src = np.repeat(img, 3, axis=2), np.repeat(src, 3, axis=2)
            no_bright = np.zeros_like(src)
            state = _build_image_fft_state(src, src, no_bright, scaled_ksize)
            res = _layered_gather_diffuse(
                img_lin=img, img_padded=src, img_diffuse_padded=src,
                img_bright_padded=no_bright, scaled_ksize=scaled_ksize,
                fft_state=state, slab_batch_size=None, **kw,
            )[0]
            out[..., c0:c0 + n] = res[..., :n]
            del res, state, img, src, no_bright
    finally:
        _LAYER_GATHER.reset(token)
    return (out,)


_reference_layers_gather.runs_with_opacity = 2      # for the layers' progress count


def _v2b_behind(
    *, img_padded, img_diffuse_padded, img_bright_padded, front_mask,
    depth_m, slab_w, kernels, defocus_ratios,
    radial_frac_map, r_centers, wedge_idx,
    kH, kW, pad, pix_scale, scaled_ksize, H, W, img_lin, alpha,
    slab_batch_size, bright_stamp_gain, cancel, a_f,
    gather_fn=None, hoisted_spectra=True,
    box_parity="legacy",
    src_mask=None,
):
    """s35 B3 V2b masked behind (locked-spec-s35-composite.md §2.4, OFF only).

    Since s35 C1 (locked-spec-s35-engines.md §2.1) the back-geometry gather is
    pluggable: ``gather_fn=None`` resolves HERE, at CALL time, to the module
    attribute :func:`_layered_gather_diffuse` (never bound as a default at def
    time, so the spies and monkeypatches on the module attribute still reach
    V2b). The full-frame hoisted image spectra are built only when the
    effective engine is the reference (the call site passes
    ``hoisted_spectra=(_engine_eff == "reference")``; never by an ``is`` test
    on the function).

    Two extra back-geometry gathers through :func:`_layered_gather_diffuse`
    with the back view's ``slab_w``, the back kernels and ``pad``:
    ``colour`` on ``(img*u, diffuse*u, bright*u)`` (the back split masked
    AFTER the split) and ``coverage`` on ``(u, u, u | 0)``, ``u = 1 - m*(1 - a_f)``
    (the OB-3 ruling of 2026-12-02, the same continuous form as V2c's
    OB-15; ``a_f`` is the front coverage ``alpha_f``, so ``u`` is exactly
    1.0 off the front and ``clip(a_f)`` on it), ``u`` reflect-padded by the
    BACK ``pad``. ``B_m = snap(colour / max(cov, 1e-3))`` with the back
    dmap ``alpha`` (the ``finish`` form of research C's prototype; the
    prototype's ``np.clip(cov, 0, 1)`` is NOT adopted, OB-2). Both gathers
    run with ``on_progress=None`` and ``emit_log=False`` so they add no stdout
    line and no sink message (§0 fact 5, G-B9). The three unmasked padded
    planes are released as soon as the masked colour set is built (this
    function ``del``s its own parameters; render() passes its only references,
    §0 fact 11); the result is used only on S_b, elsewhere ``B`` is copied
    (§2.4, D-B3).
    """
    from summicron.render._front import _V2B_COV_FLOOR, _release_freed_memory

    _ref_gather = gather_fn is None
    if gather_fn is None:
        # Resolved HERE, at call time, to the module attribute (the
        # reference gather) — never bound at def time, so the spies and
        # monkeypatches on ``convolve._layered_gather_diffuse`` still reach
        # V2b (locked-spec-s35-engines.md §2.1 / C1).
        gather_fn = _layered_gather_diffuse
    # OB-3 (user ruling 2026-12-02): the continuous mask, built exactly as
    # V2c's (_front.py): by branch (np.where), never arithmetic, so u is
    # exactly 1.0 off the front even where a_f is not finite, and clip(a_f)
    # on the front, which is the ruled 1 - m*(1 - a_f) there.
    a_f32 = np.clip(np.asarray(a_f, dtype=np.float32), 0.0, 1.0)
    u = np.where(np.asarray(front_mask, dtype=bool), a_f32,
                 np.float32(1.0)).astype(np.float32)
    del a_f32
    u_pad = np.pad(u, ((pad, pad), (pad, pad)), mode="reflect")
    del u
    up3 = u_pad[:, :, None]
    # C7 (native front-phase memory): the two masked buffer SETS used to be
    # built together before the first gather, eight padded planes resident
    # across both gathers. They are now streamed: the colour set is built,
    # consumed (its hoisted spectra too) and freed, and only then the
    # coverage set is built. Same elementwise expressions, same buffers
    # reaching gather_fn with the same bytes — a pure allocation-order
    # restructuring.
    img_u = (img_padded * up3).astype(np.float32, copy=False)
    diff_u = (img_diffuse_padded * up3).astype(np.float32, copy=False)
    br_u = (img_bright_padded * up3).astype(np.float32, copy=False)
    del up3
    # Native memory (RULINGS 2026-12-02): the unmasked padded planes (9 Pp at
    # native) are dead once the masked colour set exists — the gathers read
    # only img_u/diff_u/br_u. When the caller handed over its only references
    # (render() does, via pop), these locals are the last ones and the planes
    # die here instead of living across both gathers.
    del img_padded, img_diffuse_padded, img_bright_padded
    _release_freed_memory()  # C7b
    kw = dict(
        kernels=kernels, defocus_ratios=defocus_ratios,
        radial_frac_map=radial_frac_map, r_centers=r_centers,
        wedge_idx=wedge_idx, kH=kH, kW=kW, pad=pad, pix_scale=pix_scale,
        scaled_ksize=scaled_ksize, H=H, W=W,
        slab_batch_size=slab_batch_size, on_progress=None, cancel=cancel,
        emit_log=False, bright_stamp_gain=bright_stamp_gain,
        active_slab_cap=None,
    )
    if box_parity != "legacy":
        kw["box_parity"] = box_parity
    if src_mask is not None:
        # s40 H-a: both B_m gathers apply the per-slab source mask (the od
        # array is passed explicitly; depth_m is the back view's).
        kw["src_mask"] = src_mask
    def _run_gather(**a):
        # C7b: the reference V2b gathers skip the idle donor buffers (exact:
        # taken only when no hole is possible); engines are called as before.
        tok = _SKIP_IDLE_DONORS.set(True) if _ref_gather else None
        try:
            return gather_fn(**a)
        finally:
            if tok is not None:
                _SKIP_IDLE_DONORS.reset(tok)

    if hoisted_spectra:
        fft_c = _build_image_fft_state(img_u, diff_u, br_u, scaled_ksize)
    else:
        fft_c = None
    col, col_b, _ws, _dws, _aa = _run_gather(
        depth_m=depth_m, slab_w=slab_w, img_lin=img_lin,
        img_padded=img_u, img_diffuse_padded=diff_u, img_bright_padded=br_u,
        fft_state=fft_c, **kw,
    )
    del fft_c, img_u, diff_u, br_u  # C7: colour set dead
    # Native memory (RULINGS 2026-12-02): the gather's weight-sum returns are
    # never read, and ``col + col_b`` is formed here (the same float32 add the
    # finish below used to do) so only ONE colour plane set is resident across
    # the coverage gather; pure lifetime, the same expressions and bytes.
    del _ws, _dws, _aa
    col = col + col_b
    del col_b
    _release_freed_memory()  # C7b
    u_full = np.empty((H + 2 * pad, W + 2 * pad, 3), dtype=np.float32)
    u_full[..., 0] = u_pad
    u_full[..., 1] = u_pad
    u_full[..., 2] = u_pad
    zero3 = np.zeros((H + 2 * pad, W + 2 * pad, 3), dtype=np.float32)
    del u_pad  # C7
    if hoisted_spectra:
        fft_v = _build_image_fft_state(u_full, u_full, zero3, scaled_ksize)
    else:
        fft_v = None
    cov, _cb, _ws2, _dws2, _aa2 = _run_gather(
        depth_m=depth_m, slab_w=slab_w, img_lin=img_lin,
        img_padded=u_full, img_diffuse_padded=u_full, img_bright_padded=zero3,
        fft_state=fft_v, **kw,
    )
    del fft_v, u_full, zero3  # C7: coverage set dead
    del _cb, _ws2, _dws2, _aa2  # never read (native memory)
    _release_freed_memory()  # C7b
    behind = col / np.maximum(
        cov[..., 0], np.float32(_V2B_COV_FLOOR)
    )[:, :, None]
    del col, cov  # C7: only the finish products are needed
    a3 = alpha[:, :, None]
    return (a3 * img_lin + (1.0 - a3) * behind).astype(np.float32)


def _tiled_front_executor(plan, j, row, *, cancel=None):
    """The tiled front executor (s35 Tier C package C2,
    locked-spec-s35-engines.md §2.1 Route A): the same contract as
    :func:`summicron.render._front.reference_executor`, but every front
    convolution is one UNCHANGED ``tiled_layered_gather`` through
    :func:`summicron.render._engine_tiled.tiled_front_call` — one-row
    indicator ``slab_w`` plus the kernel slice ``kf_all[:, j:j+1]`` (facts
    3-5). The gather already divides each output by ``max(wsum, 1e-8)`` and
    zeroes it outside the read region, so no division happens here (§2.1
    "Accumulation": ``C_F += D_j; C_F += Bt_j``, ``col_i += wj·(Di_j + Bi_j)``
    with the pre-divided arrays); the raw closed-form weight sums ride along
    for the shared §2.3 pair byte-equality gate.

    Per active row: the colour call on ``(col_diff | col_bright | col_full)``
    and the coverage call on ``(cov_img | cov_bright | cov_img)`` — both on
    the shared read region ``plan["region_cc"]`` (S, fact 3); under V2c the
    inpaint colour call on ``(inp_diff | inp_bright | inp_full)`` and the
    inpaint coverage call on ``(inp_u3 | inp_u_bright | inp_u3)`` — both on
    the row's read region ``row["region_v2c"]`` (``m ∧ (w_f[j] > 0)``). The
    geometry values come from the shared plan (front K, pad, pix_scale,
    ``kf_all``, the field maps, the stamp gain): never the back pass's K or
    tile plan (§2.3). The ``_engine_tiled`` import is lazy (inside the
    function), so the tiled module stays off the reference hot path.
    """
    from summicron.render._engine_tiled import tiled_front_call
    from summicron.render._front import _release_freed_memory

    _geom = dict(
        kf_all=plan["kf_all"],
        radial_frac_map=plan["radial_frac_map"],
        r_centers=plan["r_centers"],
        wedge_idx=plan["wedge_idx"],
        front_scaled=plan["front_scaled"],
        front_pad=plan["front_pad"],
        pix_scale=plan["pix_scale"],
        H=plan["H"], W=plan["W"],
        bright_stamp_gain=plan["bright_stamp_gain"],
        cancel=cancel,
    )
    if "box_parity" in plan:
        # s37 C1: passed only under odd (legacy _geom unchanged).
        _geom["box_parity"] = plan["box_parity"]
    D, Bt, wc = tiled_front_call(
        j=j, kind="colour",
        img_diffuse_pad=row["col_diff"], img_bright_pad=row["col_bright"],
        img_full_pad=row["col_full"], region=plan["region_cc"], **_geom)
    _release_freed_memory()
    # C7: cov_img is read ONCE and bound to a local — the row dict is
    # non-caching (every read rebuilds), and the pre-C7 call passed ONE
    # object in both plane slots (the same identity the spy at
    # test_s35_engines_front.py:1517 classifies on and the single plane the
    # row_cov moment of the estimator counts; convolve.py:601-603).
    _cov_img_buf = row["cov_img"]
    Dv, _Btv, wv = tiled_front_call(
        j=j, kind="coverage",
        img_diffuse_pad=_cov_img_buf, img_bright_pad=row["cov_bright"],
        img_full_pad=_cov_img_buf, region=plan["region_cc"], **_geom)
    del _cov_img_buf  # C7: the buffer dies with the call
    # C7b: ``Dv[..., 0]`` is a strided view that would keep the whole
    # (H, W, 3) coverage result alive for the row; the contiguous copy has
    # the same values (the consumer is ``A_F += arrays["cov"]``).
    _cov = np.ascontiguousarray(Dv[..., 0])
    del Dv, _Btv
    _release_freed_memory()
    result = {
        "col": D,
        "col_bright": Bt,
        "wsum_c": wc,
        "cov": _cov,
        "wsum_v": wv,
    }
    if plan["v2c"]:
        reg_i = row["region_v2c"]
        # C7 (native front-phase memory): the five inpaint padded buffers
        # are built for THIS ROW through the shared _front builders (same
        # elementwise expressions as the plan's lazy inp_* entries, so the
        # bytes are identical) and freed between the two calls. They no
        # longer sit resident in the shared plan across the whole phase
        # (~1.5 GiB at native).
        from summicron.render._front import (
            _v2c_colour_arrays, _v2c_cov_arrays,
        )

        _if, _id, _ib = _v2c_colour_arrays(plan)
        Di, Bi, wi = tiled_front_call(
            j=j, kind="inpaint_colour",
            img_diffuse_pad=_id, img_bright_pad=_ib,
            img_full_pad=_if, region=reg_i, **_geom)
        del _if, _id, _ib
        _release_freed_memory()
        _iu3, _iub = _v2c_cov_arrays(plan)
        Dv2, _Bv2, wiv = tiled_front_call(
            j=j, kind="inpaint_coverage",
            img_diffuse_pad=_iu3, img_bright_pad=_iub,
            img_full_pad=_iu3, region=reg_i, **_geom)
        del _iu3, _iub
        # §2.1 engines' formula: Di and Bi are already divided by the same
        # closed-form wsum inside the gather; (Di + Bi) is the inpaint colour.
        # C7b: the sum is formed in place in Di (float32 addition is
        # commutative, so the bytes equal ``Di + Bi``) and Bi dies at once.
        Di += Bi
        del Bi, _Bv2
        result["inp_col"] = Di
        result["wsum_i"] = wi
        result["inp_cov"] = np.ascontiguousarray(Dv2[..., 0])
        del Dv2
        result["wsum_iv"] = wiv
        _release_freed_memory()
    return result


def _gpu_front_executor(plan, j, row, *, cancel=None):
    """The gpu front executor (s35 Tier C package C3,
    locked-spec-s35-engines.md §2.1 Route A, §3 C3): the exact gpu mirror of
    :func:`_tiled_front_executor` — the same contract as
    :func:`summicron.render._front.reference_executor`, but every front
    convolution is one UNCHANGED ``gpu_layered_gather`` through
    :func:`summicron.render._engine_gpu.gpu_front_call` — one-row indicator
    ``slab_w`` plus the kernel slice ``kf_all[:, j:j+1]`` (facts 3-5). The
    gather already divides each output by ``max(wsum, 1e-8)`` and zeroes it
    outside the read region, so no division happens here (§2.1
    "Accumulation": ``C_F += D_j; C_F += Bt_j``, ``col_i += wj·(Di_j + Bi_j)``
    with the pre-divided arrays); the raw closed-form weight sums ride along
    for the shared §2.3 pair byte-equality gate.

    Per active row: the colour call on ``(col_diff | col_bright | col_full)``
    and the coverage call on ``(cov_img | cov_bright | cov_img)`` — both on
    the shared read region ``plan["region_cc"]`` (S, fact 3); under V2c the
    inpaint colour call on ``(inp_diff | inp_bright | inp_full)`` and the
    inpaint coverage call on ``(inp_u3 | inp_u_bright | inp_u3)`` — both on
    the row's read region ``row["region_v2c"]`` (``m ∧ (w_f[j] > 0)``). The
    geometry values come from the shared plan (front K, pad, pix_scale,
    ``kf_all``, the field maps, the stamp gain): never the back pass's K or
    tile plan (§2.3). The ``_engine_gpu`` import is lazy (inside the
    function), so the gpu module — and through it mlx, which the module only
    ever imports inside its own functions — stays off the reference and
    tiled hot paths (FAST never imports mlx).
    """
    from summicron.render._engine_gpu import gpu_front_call
    from summicron.render._front import _release_freed_memory

    _geom = dict(
        kf_all=plan["kf_all"],
        radial_frac_map=plan["radial_frac_map"],
        r_centers=plan["r_centers"],
        wedge_idx=plan["wedge_idx"],
        front_scaled=plan["front_scaled"],
        front_pad=plan["front_pad"],
        pix_scale=plan["pix_scale"],
        H=plan["H"], W=plan["W"],
        bright_stamp_gain=plan["bright_stamp_gain"],
        cancel=cancel,
    )
    if "box_parity" in plan:
        # s37 C1: passed only under odd (legacy _geom unchanged).
        _geom["box_parity"] = plan["box_parity"]
    D, Bt, wc = gpu_front_call(
        j=j, kind="colour",
        img_diffuse_pad=row["col_diff"], img_bright_pad=row["col_bright"],
        img_full_pad=row["col_full"], region=plan["region_cc"], **_geom)
    _release_freed_memory()
    # C7: cov_img is read ONCE and bound to a local — the row dict is
    # non-caching (every read rebuilds), and the pre-C7 call passed ONE
    # object in both plane slots (the same identity the spy at
    # test_s35_engines_front.py:1517 classifies on and the single plane the
    # row_cov moment of the estimator counts; convolve.py:601-603).
    _cov_img_buf = row["cov_img"]
    Dv, _Btv, wv = gpu_front_call(
        j=j, kind="coverage",
        img_diffuse_pad=_cov_img_buf, img_bright_pad=row["cov_bright"],
        img_full_pad=_cov_img_buf, region=plan["region_cc"], **_geom)
    del _cov_img_buf  # C7: the buffer dies with the call
    # C7b: ``Dv[..., 0]`` is a strided view that would keep the whole
    # (H, W, 3) coverage result alive for the row; the contiguous copy has
    # the same values (the consumer is ``A_F += arrays["cov"]``).
    _cov = np.ascontiguousarray(Dv[..., 0])
    del Dv, _Btv
    _release_freed_memory()
    result = {
        "col": D,
        "col_bright": Bt,
        "wsum_c": wc,
        "cov": _cov,
        "wsum_v": wv,
    }
    if plan["v2c"]:
        reg_i = row["region_v2c"]
        # C7 (native front-phase memory): per-row inpaint buffers via the
        # shared _front builders (mirror of the tiled executor; identical
        # bytes), freed between the two calls — the plan keeps its inp_*
        # entries un-materialised for the engines.
        from summicron.render._front import (
            _v2c_colour_arrays, _v2c_cov_arrays,
        )

        _if, _id, _ib = _v2c_colour_arrays(plan)
        Di, Bi, wi = gpu_front_call(
            j=j, kind="inpaint_colour",
            img_diffuse_pad=_id, img_bright_pad=_ib,
            img_full_pad=_if, region=reg_i, **_geom)
        del _if, _id, _ib
        _release_freed_memory()
        _iu3, _iub = _v2c_cov_arrays(plan)
        Dv2, _Bv2, wiv = gpu_front_call(
            j=j, kind="inpaint_coverage",
            img_diffuse_pad=_iu3, img_bright_pad=_iub,
            img_full_pad=_iu3, region=reg_i, **_geom)
        del _iu3, _iub
        # §2.1 engines' formula: Di and Bi are already divided by the same
        # closed-form wsum inside the gather; (Di + Bi) is the inpaint colour.
        # C7b: the sum is formed in place in Di (float32 addition is
        # commutative, so the bytes equal ``Di + Bi``) and Bi dies at once.
        Di += Bi
        del Bi, _Bv2
        result["inp_col"] = Di
        result["wsum_i"] = wi
        result["inp_cov"] = np.ascontiguousarray(Dv2[..., 0])
        del Dv2
        result["wsum_iv"] = wiv
        _release_freed_memory()
    return result


_ENGINE_NAMES = ("reference", "tiled", "gpu")


def render(
    image_srgb: np.ndarray,
    tensor: dict,
    *,
    depth_m: np.ndarray,
    hdr_source: str = "none",
    bright_thresh: float = 1e9,
    bright_pass_region_size: int = 31,
    bright_pass_floor: float = 0.10,
    bright_pass_norm_pct: float = 99.0,
    occlusion_compositing: str = "off",
    slab_batch_size: int | None = None,
    on_progress: _OnProgress = None,
    cancel: threading.Event | None = None,
    stats: dict | None = None,
    bright_stamp_gain: float | None = None,
    engine: str = "reference",
    front_focus: bool = False,
    front_mask: np.ndarray | None = None,
    back_blend: str = "legacy",
    box_parity: str = "legacy",
    back_halo: str = "off",
    edge_layers: str = "off",
    _linear_depth: bool = False,
    wedge_blend: str = "legacy",
) -> tuple[np.ndarray, np.ndarray]:
    """Bin-and-convolve render pipeline.

    s44: ``wedge_blend`` ("legacy" default, "linear"; API-only;
    ``RenderOptions`` defaults to "linear") is how the PSF turns with the field
    angle. "legacy": 8 wedges, each pixel takes the
    one it is in. "linear": 64 wedges, each pixel blends the two whose centres
    are nearest in angle. Every engine and every gather.

    s42 (0.6.0): ``edge_layers`` ("off" default, "on", "auto"; API-only). The
    engines render depth-ordered edge layers (``_layers``) in place of the
    halo fix and the front pass when the depth map has a step to cut at; with no
    step it runs today's path. "on" is strict (``ValueError``). "auto" acts for
    every lens and engine, when ``back_halo`` is "auto" too. Under both, too
    little memory raises ``MemoryBudgetError``; there is no fallback look.
    ``render()`` cannot tell the mapping from ``depth_m``: the caller passes
    "on" only under the signed DIOPTER mapping, and says ``_linear_depth=True``
    with "auto" under the linear one, which then only prints a ``note:``.

    s40 (0.5.5, locked-spec-r9.md): ``back_halo`` ("off" default, "on",
    "auto"; API-only) adds H-a, the per-slab source mask inside the back and
    V2b gathers (``_halo.mask_weights``), and H-c, the depth-scaled spill
    taper on the final linear output (``_halo.spill_taper``). All three
    engines (reference, tiled, gpu); see ``_resolve.resolve_back_halo``.
    ``"auto"`` is also off, with a ``note:`` line, for a tensor whose
    ``_halo.lsf_slope`` is above ``_halo.AUTO_MAX_SLOPE`` (petzval85, or a
    ``--tensor`` file that blurs as strongly).

    s35 A5 (locked-spec-s35.md §3, the fixed front switch): ``front_focus``
    (default False) only has an effect for a schema 2.0 tensor together with a
    non-None ``front_mask`` (the float64-sign front mask from
    ``signed_equivalent_depth`` / ``signed_tap_focus_shift``, E2). With it the
    back pass runs today's unchanged code on the BACK VIEW (front pixels enter
    it at z_t = z_focus, the focus delta, E4). s35 B3 (locked-spec-
    s35-composite.md §2.1-2.8) replaces the Tier A splice with the front-over
    composite: after the identity snap, the V2b masked behind (OFF only,
    §2.4/OB-4) and ONE additive front group (V2, ``_front.front_composite``)
    composite over the sharp subject on the support S, copied outside it
    (``output = where(S, (C_F + t*b*B') / max(A_F + t*b, eps), B)`` with
    ``t = max(0, 1 - A_F)``, the OB-11 spec default). s35 B4 adds V2c
    (front-inpaint, OB-1 option ii / OB-10): the masked behind gather with
    the OB-15 continuous mask ``u = 1 - m*(1 - a_f)`` (RULINGS 2026-11-20;
    V2b uses the same form since OB-3, RULINGS 2026-12-02) through the FRONT
    kernel at each front pixel's own node,
    weighted at the output by ``m * w_f[j]``; the composite becomes
    ``(C_F + t*(b*B' + m*r*cov_i*B_i)) / max(A_F + t*bc, eps)`` with the
    OB-10 continuous ramp ``r`` and ``bc = b + m*r*cov_i`` (the
    ``_front._V2C_ENABLED`` False mutant reproduces the B3 form byte-
    exactly). Under ON the V2c inpaint buffers are the same as under OFF.
    ``render(..., front_focus=True)`` with ``front_mask=None`` is byte-identical
    to ``front_focus=False`` on any tensor (spec §2); with a v1 tensor the
    render is byte-identical to today whatever the switch. With front pixels
    present, both fast engines render the front pass — tiled (s35 Tier C,
    C2) and gpu (C3, RULINGS 2026-11-22: the E8 refusal removed by name) —
    and refuse only the §2.3 front-geometry cases.

    ``engine`` (S33): ``"reference"`` (default, the exact full-frame path,
    byte-identical), ``"tiled"`` (opt-in tiled overlap-save CPU engine) or
    ``"gpu"`` (opt-in MLX engine on Apple silicon, same tiles and kernel bank
    as ``"tiled"``; an unavailable gpu engine raises ``ValueError`` first,
    before any other engine rule, with or without occlusion compositing).
    With ``occlusion_compositing="on"`` ``"tiled"`` and ``"gpu"`` run the
    reference engine and print one ``note:`` line.

    ``stats`` (CLI-1b): opt-in diagnostics sink. When a dict is passed it is
    filled with ``bright_pixels_pct`` (float), ``alpha_mean`` (float) and
    ``acc_alpha`` (the full per-pixel ``(H, W)`` accumulated-alpha map, on
    both the occlusion-ON and OFF paths). Q-a adds (references, no copies):
    ``alpha`` ((H, W) identity-snap alpha), ``dmap`` ((H, W) defocus map) and
    ``img_lin`` ((H, W, 3) linear reference input); ``defocus_ratios`` is
    surfaced by ``_run_render_pipeline`` via its private ``_eval_sink``, not
    by this ``stats`` dict. The return arity stays 2. S22 S1 adds
    ``knee_ratio`` (float): the identity-snap knee used (always ``D_KNEE_LAYERED``).

    ``bright_stamp_gain`` (S22 S1): ``None`` (default) = peak stamp for the
    bright pass (today's arithmetic, bit-identical); a positive finite float =
    L1 stamp (``kernel * gain``).

    Parameters
    ----------
    image_srgb : (H, W, 3) float32 in [0, 1] sRGB gamma
    tensor : dict from load_tensor()
    depth_m : (H, W) float32 in meters, distance-indexed depth map (required).
        Requires tensor with object_distances_m metadata.
    hdr_source : {"none", "macos"}, default "none"
        Input is LDR sRGB when "none" (existing path, bit-identical to P1.7).
        Otherwise the input is already extended-linear HDR float32: skip the
        `max <= 1.001` guard (replaced with `isfinite` check) and the
        `srgb_to_linear` round-trip, and return linear float32 WITHOUT
        clipping / sRGB gamma / uint8 cast. Caller (main()) tonemaps and
        finalizes post-render. See doc/plan/phase1/section8/locked-spec-
        hdr-access.md.

    Returns
    -------
    output_srgb_u8 : (H, W, 3) uint8 sRGB — LDR path only
    output_linear : (H, W, 3) float32 linear

    When ``hdr_source != "none"`` the first tuple element is the SAME linear
    float32 array as ``output_linear`` (no uint8 cast inside render()); the
    caller is responsible for tonemap + gamma + cast.

    P1.9.1: a per-pixel α(defocus) blend runs after the convolve accumulator
    and peak-mode auto-exposure divide. With ``α = cos²(π/2 · min(dmap/D_KNEE_LAYERED,
    1))`` (module constant ``D_KNEE_LAYERED = 0.10``), in-focus pixels (``dmap=0``)
    return the linearized input bit-exactly while out-of-focus pixels
    (``dmap ≥ D_KNEE_LAYERED``) see the raw convolved output; intermediate defocus
    cross-fades smoothly with C¹ continuity at both endpoints. The blend
    happens once in linear space so LDR and HDR paths share the same math.

    Sentinel idiom note (``bright_thresh=1e9``)
    -------------------------------------------
    ``bright_thresh`` defaults to ``1e9`` — a deliberate large-finite
    sentinel that disables the bright-pass split (no pixels exceed it on
    LDR sRGB). It is NOT a magic-number leak; the value is the documented
    P1.10.4 back-compat killswitch ("``bright_thresh=1e9`` keeps pre-P1.11
    callers and synthetic fixtures bit-identical"). 13 testsites currently
    pass this sentinel explicitly; refactoring to a typed sentinel
    (``BRIGHT_THRESH_DISABLED = ...`` constant or ``bright_pass: bool``
    flag) is deferred.

    """
    if stats is not None and not isinstance(stats, dict):
        raise TypeError(
            f"stats must be a dict or None; got {type(stats).__name__}"
        )
    if bright_stamp_gain is not None:
        if (
            isinstance(bright_stamp_gain, bool)
            or not isinstance(bright_stamp_gain, (int, float, np.integer, np.floating))
            or not np.isfinite(bright_stamp_gain)
            or not bright_stamp_gain > 0
        ):
            raise ValueError(
                f"bright_stamp_gain must be a positive finite number or None, "
                f"got {bright_stamp_gain!r}"
            )
    # s35 A5 (fixed front switch): the same strict rule as RenderOptions —
    # a truthy string from a GUI/namespace must never silently turn the
    # signed path on (byte-identity of the folded path depends on it).
    if not isinstance(front_focus, bool):
        raise ValueError("front_focus must be a bool")

    # CLI-1a A3.1b: kernel-L1 guard on the raw tensor (replaces the deleted
    # split-energy gate's only unique catch). Zero slices are exempt.
    ks = np.asarray(tensor["kernels"]).sum(axis=(-2, -1))
    bad = (~np.isfinite(ks)) | ((ks != 0) & (np.abs(ks - 1.0) > 0.05))
    if bad.any():
        _bv = ks[bad]
        _fin = _bv[np.isfinite(_bv)]
        _rep = float(_fin[np.argmax(np.abs(_fin - 1.0))]) if _fin.size else float(_bv[0])
        _nf = "" if _fin.size == _bv.size else " (non-finite NaN/Inf kernel sum present)"
        raise RuntimeError(
            f"Gate FAIL: kernel energy ratio {_rep:.4f}{_nf} "
            f"(expected L1-normalized kernels)"
        )

    # P1.11 R1: negative bright_thresh is coerced to 0 (bright path then covers
    # the full image). Rejecting non-finite outright — NaN/Inf makes no sense.
    if not np.isfinite(bright_thresh):
        raise ValueError(
            f"bright_thresh must be finite, got {bright_thresh!r}"
        )
    bright_thresh = float(max(bright_thresh, 0.0))
    if not isinstance(wedge_blend, str) or wedge_blend not in ("legacy", "linear"):
        raise ValueError("wedge_blend must be 'legacy' or 'linear'")

    # P1.8 bug 3: explicit hdr_source validation (Python None != "none" string
    # used to silently drop into the HDR branch).
    if hdr_source not in ("none", "macos"):
        raise ValueError(
            f"hdr_source must be 'none' or 'macos', got {hdr_source!r}"
        )

    from summicron.render._resolve import EDGE_LAYERS_VALUES
    if not isinstance(edge_layers, str) or edge_layers not in EDGE_LAYERS_VALUES:
        raise ValueError("edge_layers must be 'off', 'on' or 'auto'")

    # s37 B1: the fixed back-blend switch (a non-str value is rejected too).
    if not isinstance(back_blend, str) or back_blend not in ("legacy", "tent"):
        raise ValueError("back_blend must be 'legacy' or 'tent'")
    if not isinstance(box_parity, str) or box_parity not in ("legacy", "odd"):
        raise ValueError("box_parity must be 'legacy' or 'odd'")
    # S33 engine switch (locked-spec-S33-tiled 3.2, steps 1-3).
    if engine not in _ENGINE_NAMES:
        raise ValueError(
            f"engine must be one of {_ENGINE_NAMES!r}, got {engine!r}"
        )
    # s41: a coarse-pitch tensor is refused above its zoom limit, before any
    # other work (the gpu availability check included).
    _ss = getattr(image_srgb, "shape", ())
    if len(_ss) >= 2 and isinstance(tensor, dict):
        _msg = _scale_guard.refusal(
            _ss[0], _ss[1], tensor.get("corpus_ref_long_edge"), tensor.get("pitch_mult", 1)
        )
        if _msg is not None:
            raise ValueError(_msg)
    if engine == "gpu":
        from summicron.render._engine_gpu import availability

        _gpu_reason = availability()
        if _gpu_reason is not None:
            raise ValueError(
                f"engine 'gpu' is not available: {_gpu_reason} (install the "
                f"[gpu] extra on Apple silicon, or use --engine reference or "
                f"tiled)"
            )

    # R-occlusion-layering: validate occlusion_compositing mode. "off"
    # (default) is the bit-identical kill-switch; "on" dispatches to the
    # parallel _layered_composite() helper (premultiplied-alpha layered OVER).
    if occlusion_compositing not in ("off", "on"):
        raise ValueError(
            f"occlusion_compositing must be 'off' or 'on', "
            f"got {occlusion_compositing!r}"
        )

    # P1.10: validate region-aware bright-pass kwargs.
    if (
        not isinstance(bright_pass_region_size, (int, np.integer))
        or bool(isinstance(bright_pass_region_size, bool))
        or bright_pass_region_size < 0
        or bright_pass_region_size > 255
    ):
        raise ValueError(
            f"bright_pass_region_size must be int in [0, 255], "
            f"got {bright_pass_region_size!r}"
        )
    if not np.isfinite(bright_pass_floor) or not (
        0.0 <= float(bright_pass_floor) <= 1.0
    ):
        raise ValueError(
            f"bright_pass_floor must be in [0.0, 1.0], got {bright_pass_floor!r}"
        )
    if not np.isfinite(bright_pass_norm_pct) or not (
        50.0 <= float(bright_pass_norm_pct) <= 100.0
    ):
        raise ValueError(
            f"bright_pass_norm_pct must be in [50.0, 100.0], "
            f"got {bright_pass_norm_pct!r}"
        )

    # Bug 3: validate / coerce input dtype
    if image_srgb.dtype == np.uint8:
        image_srgb = image_srgb.astype(np.float32) / 255.0
    elif np.issubdtype(image_srgb.dtype, np.floating):
        if hdr_source == "none":
            if image_srgb.max() > 1.0 + 1e-3:
                raise ValueError(
                    f"Float input max {image_srgb.max():.4f} > 1.0; "
                    "expected [0, 1] sRGB"
                )
        else:
            # HDR branch: extended-linear float32 may exceed 1.0 by design.
            # Only reject NaN/Inf which cannot come from a valid HDR decode.
            if not np.isfinite(image_srgb).all():
                raise ValueError(
                    "HDR input contains non-finite values "
                    "(NaN/Inf); expected finite extended-linear float32"
                )
    else:
        raise ValueError(f"Unsupported dtype {image_srgb.dtype}; expected float32 or uint8")

    H, W = image_srgb.shape[:2]

    # Step 2: linearize (skip if input is already extended-linear HDR)
    if hdr_source == "none":
        img_lin = srgb_to_linear(image_srgb)
    else:
        img_lin = image_srgb.astype(np.float32, copy=False)

    # depth_m -> dmap via entry-point interp
    object_distances_m = tensor.get("object_distances_m")
    if object_distances_m is None:
        raise ValueError(
            "depth_m requires tensor with object_distances_m metadata"
        )
    defocus_ratios_axis = tensor["defocus_ratios"]
    depth_m = np.asarray(depth_m)
    if depth_m.shape != (H, W):
        raise ValueError(
            f"depth_m shape {depth_m.shape} != image (H,W) = ({H}, {W})"
        )

    # --- s35 A5 (E2/E4): the signed front side, decided by branch only. ----
    # "signed" requires the fixed switch on AND a schema 2.0 tensor AND a
    # non-None front mask; every other combination keeps today's folded path
    # byte-for-byte. When signed and the mask has pixels, the back pass sees
    # the BACK VIEW: front pixels enter it at z_t = z_focus (the focus delta).
    from summicron.render._resolve import resolve_front
    _side = resolve_front(front_focus, tensor.get("schema_version", "1.0"))
    _front_block = tensor.get("front")
    _signed = _side == "signed" and _front_block is not None and front_mask is not None
    front_any = False
    z_t_signed = None
    if _signed:
        # CF FIX-2 / CF2 FIX-3(c): the front K is taken from the kernel
        # array's own side everywhere downstream. A hand-built dict whose
        # front kernels are not square is refused on EVERY engine with a
        # ValueError before any gather (audit engines r1 FIX-4: the check
        # was reference-only, so tiled / gpu rendered it when the scene had
        # no front pixels or with occlusion compositing on; the tiled / gpu
        # one-line text, pinned by tests, still fires first when the
        # effective engine is tiled / gpu and front pixels exist), and a
        # square stack whose 'box' metadata
        # disagrees with the kernel side is refused on every engine, instead
        # of rendering with a box-sized support (DC-16).
        _fk_shape = np.asarray(_front_block["kernels"]).shape
        _fk_side = int(_fk_shape[-1])
        _engine_text_first = (
            engine in ("tiled", "gpu")
            and occlusion_compositing != "on"
            and bool(np.asarray(front_mask, dtype=bool).any())
        )
        if _fk_shape[-2] != _fk_side and not _engine_text_first:
            raise ValueError(
                f"front kernels must be square; got ({_fk_shape[-2]}, "
                f"{_fk_side}); refusing a non-square front support"
            )
        if _fk_shape[-2] == _fk_side and int(_front_block["box"]) != _fk_side:
            raise ValueError(
                f"front box metadata {int(_front_block['box'])} != front "
                f"kernel side {_fk_side}; refusing a clipped front support"
            )
        front_mask = np.asarray(front_mask, dtype=bool)
        if front_mask.shape != (H, W):
            raise ValueError(
                f"front_mask shape {front_mask.shape} != image (H,W) = "
                f"({H}, {W})"
            )
        front_any = bool(front_mask.any())
        from summicron.render._resolve import refuse_peak_front
        refuse_peak_front(front_any, bright_stamp_gain, bright_thresh)
        if front_any:
            # C7b: the image / depth load left several GiB of freed pages in
            # the resident set (macOS); return them before anything big is
            # allocated. Front renders only: the folded path stays as it was.
            from summicron.render._front import _release_freed_memory

            _release_freed_memory()
            z_t_signed = np.asarray(depth_m, dtype=np.float32)
            depth_m = np.where(
                front_mask, np.float32(float(object_distances_m[0])),
                z_t_signed,
            ).astype(np.float32)

    dmap = np.interp(
        depth_m, object_distances_m, defocus_ratios_axis
    ).astype(np.float32)

    kernels = tensor["kernels"]         # (R, D, kH, kW)
    radial_edges = tensor["radial_edges"]
    defocus_ratios = tensor["defocus_ratios"]

    kH, kW = kernels.shape[2], kernels.shape[3]

    # P1.audit Item 6 / R-native-mem item 7: pixel fast-path gate here (same
    # call site as before: error order unchanged, nothing large allocated yet).
    # The byte-budget guard runs below, once ``scaled_ksize`` is known and
    # before ``np.pad`` and every large allocation.
    # Suggestion also fits the byte budget (guard defaults for kernel size).
    _pixel_guard(
        H, W, int(kernels.shape[1]),
        occlusion=(occlusion_compositing == "on"),
        n_radial=int(kernels.shape[0]),
        slab_batch_size=slab_batch_size,
    )

    # ------------------------------------------------------------------
    # P0.2: radial/depth decoupling. Build a per-pixel spatial
    # radial_frac_map (fraction of half-diagonal). Partition pixels into
    # N_r = len(r_centers) - 1 = 11 radial slabs, and run one kernel
    # blend per (defocus_bin, radial_slab) pair. Replaces the broken
    # `radial_frac = np.sqrt(d_center)` selection which produced
    # position-independent kernels for every in-focus pixel. See
    # doc/plan/phase0/section10/locked-spec-radial-decouple.md.
    # ------------------------------------------------------------------
    cy_opt = (H - 1) / 2.0
    cx_opt = (W - 1) / 2.0
    max_radial = float(np.hypot(cy_opt, cx_opt))
    if max_radial < 1e-6:
        # Degenerate (e.g., 1x1 image): no spatial radial variation.
        radial_frac_map = np.zeros((H, W), dtype=np.float32)
    else:
        ys_r = np.arange(H, dtype=np.float32) - np.float32(cy_opt)
        xs_r = np.arange(W, dtype=np.float32) - np.float32(cx_opt)
        radial_frac_map = (
            np.hypot(ys_r[:, None], xs_r[None, :]) / np.float32(max_radial)
        ).astype(np.float32)
    # P1.audit Item 5: assert→raise for input/shape gates → ValueError.
    if radial_frac_map.min() < 0.0:
        raise ValueError("radial_frac_map has negative values")
    if radial_frac_map.max() > 1.001:
        raise ValueError(
            f"radial_frac_map max {radial_frac_map.max()} > 1.001"
        )

    # ------------------------------------------------------------------
    # P1.0: Angular wedge assignment for per-pixel kernel rotation.
    # Precompute an integer wedge index (0..N_ANG-1) for every pixel.
    # Uses the same ys_r, xs_r displacement arrays from radial_frac_map.
    # ------------------------------------------------------------------
    if max_radial < 1e-6:
        wedge_idx = np.zeros(
            (H, W), dtype=np.float32 if wedge_blend == "linear" else np.int32)
    else:
        theta_map = np.arctan2(ys_r[:, None], xs_r[None, :])  # [-pi, pi]
        if wedge_blend == "linear":
            # s44: angular position, integers at the wedge centres
            wedge_idx = np.mod(
                (theta_map + np.pi) / (2 * np.pi) * N_ANG_BLEND - 0.5, N_ANG_BLEND
            ).astype(np.float32)
        else:
            wedge_idx = ((theta_map + np.pi) / (2 * np.pi) * N_ANG).astype(np.int32) % N_ANG
        del theta_map  # R-native-mem item 5: never read again (~1 plane)

    r_centers = 0.5 * (radial_edges[:-1] + radial_edges[1:])
    # Radial kernel blend uses `_radial_basis_weights(radial_frac_map, r_centers)`
    # directly (per-pixel partition of unity); no spatial slab POU is built.

    # Pixel-scale: shrink kernels when rendering images smaller than corpus ref.
    # Only activate when corpus_ref_long_edge is explicitly present in the
    # tensor dict (set by load_tensor or by the caller).
    corpus_ref = tensor.get("corpus_ref_long_edge")
    if corpus_ref is not None:
        if not (np.isfinite(corpus_ref) and corpus_ref > 0):
            raise ValueError(
                f"corpus_ref_long_edge must be finite and > 0; got {corpus_ref!r}"
            )
        pix_scale = max(H, W) / corpus_ref
    else:
        pix_scale = 1.0  # no scaling when metadata absent (hand-crafted tensors)
    if pix_scale < 0.95:
        scaled_ksize = max(3, int(round(kH * pix_scale)) | 1)  # force odd
    else:
        scaled_ksize = kH
    pad = scaled_ksize // 2

    # S33 engine switch, steps 3-4: resolve the effective engine (pure), then
    # refuse an unsupported tiled configuration before the memory guard.
    from summicron.render._resolve import resolve_engine

    _engine_eff, _engine_note = resolve_engine(engine, occlusion_compositing)
    if _engine_eff in ("tiled", "gpu"):
        _tiled_why = None
        if kH != kW:
            _tiled_why = f"a non-square kernel ({kH}x{kW})"
        elif scaled_ksize > 255:
            _tiled_why = f"a kernel side {scaled_ksize} > 255"
        elif _engine_eff == "gpu" and pad != scaled_ksize // 2:
            _tiled_why = f"a non-standard pad ({pad})"
        elif _engine_eff == "gpu" and kernels.shape[0] < 2:
            _tiled_why = f"fewer than 2 radial bins ({kernels.shape[0]})"
        # (for tiled a non-standard pad is refused inside
        # ``tiled_layered_gather``; here ``pad == scaled_ksize // 2`` by
        # construction.)
        if _tiled_why is not None:
            raise ValueError(
                f"engine '{_engine_eff}' is not available for {_tiled_why}; "
                f"use --engine reference"
            )

    # s35 A5 (E8), C2 / C3 (locked-spec-s35-engines.md §2.3): both fast
    # engines render front-focus layers — tiled from C2, gpu from C3 (Route A,
    # §2.1). The E8 refusal (a gpu + front_focus ValueError) is REMOVED BY
    # NAME for both (fact 10 / OC-9, RULINGS 2026-11-22): no such refusal is
    # raised anywhere in this module anymore (historical "E8" references in
    # comments and docstrings record the removal; no refusal MESSAGE is
    # produced), and neither engine falls back to the reference (ruling 5).
    # Keyed on the EFFECTIVE engine: a tiled/gpu request with
    # --occlusion-compositing on is already demoted to reference by
    # resolve_engine (that render IS a Tier A render), so it must run — with
    # its demotion note — and not refuse.

    # s35 C2 (tiled) / C3 (gpu), §2.3: the front-GEOMETRY refusal for the
    # tiled and gpu engines, applied only when front pixels exist and BEFORE
    # the first ``_memory_guard`` and ``np.pad``. Same scaled-K formula as
    # the E7 second guard below. The shipped boxes (251 / 243) never trigger
    # it; a shipped box >= 257 goes back to the user (Q12b) — never a
    # fallback, one ``render:`` line, exit 2 (the ValueError reaches
    # run_cli_render's contract).
    if front_any and _engine_eff in ("tiled", "gpu"):
        _fk_shape = np.asarray(_front_block["kernels"]).shape
        _fkh, _fcw = int(_fk_shape[-2]), int(_fk_shape[-1])
        if _fkh != _fcw:
            raise ValueError(
                f"engine '{_engine_eff}' is not available for a "
                f"non-square front kernel ({_fkh}x{_fcw}); "
                f"use --engine reference"
            )
        if _fkh % 2 == 0:
            raise ValueError(
                f"engine '{_engine_eff}' is not available for an "
                f"even-sided front kernel; use --engine reference"
            )
        # The tested K is the SQUARE KERNEL SIDE (what the engine really
        # transforms), scaled exactly as the E7 guard below scales it. For
        # every schema-2.0 front block ``box == kernels.shape[-1]``, so the
        # shipped boxes (251 / 243) and the geometry tests behave identically
        # either way; reading the array closes the mismatch hole (a box of
        # 251 with 257-sided kernels can never reach the tile schedule).
        _front_k_tiled = (
            max(3, int(round(_fkh * pix_scale)) | 1)
            if pix_scale < 0.95 else int(_fkh)
        )
        if _front_k_tiled > 255:
            raise ValueError(
                f"engine '{_engine_eff}' is not available for a "
                f"front kernel side {_front_k_tiled} > 255; "
                f"use --engine reference"
            )

    # s40: resolve ``back_halo`` (pure; explicit "on" is strict). "auto" is a
    # candidate until the tensor's blur strength (s41 R-HO) and then the effective
    # engine's memory guard (with the halo terms) admit it.
    from summicron.render import _halo
    from summicron.render._resolve import (
        BACK_HALO_NOTE_GUARD, BACK_HALO_NOTE_ON, BACK_HALO_NOTE_STRONG,
        EDGE_LAYERS_LINE_ON, edge_layers_auto_acts, edge_layers_auto_skip,
        edge_layers_refusal,
        resolve_back_halo,
    )

    _halo_mode = resolve_back_halo(
        back_halo, occlusion_compositing, back_blend, _engine_eff,
        front_focus=_signed)   # the mapping that actually runs (A2.2), not the flag
    _halo_asked = _halo_mode        # s42: what edge_layers "auto" goes by
    if _halo_mode != "off" and tensor.get("corpus_ref_long_edge") is None:
        if _halo_mode == "on":
            raise ValueError(
                "back_halo='on' needs corpus_ref_long_edge in the tensor")
        _halo_mode = "off"
    _halo_resolved = _halo_mode     # before the blur-strength rule
    # Computed once, here; the spill taper below reuses it.
    _halo_slope = _halo.lsf_slope(tensor) if _halo_mode != "off" else None
    _too_strong = _halo_mode == "auto" and _halo.auto_too_strong(_halo_slope)
    if _too_strong:
        _halo_mode = "off"
    # s35 A5 (E7): the front box at the job pitch, for both memory guards (the
    # layers' below and ``_guards``' front phase). ``front_any`` and the layers
    # both imply ``_signed``, so the block exists wherever it is read.
    _front_scaled_guard = None
    if _signed:
        _front_box = int(_front_block["box"])
        _front_scaled_guard = (
            max(3, int(round(_front_box * pix_scale)) | 1)
            if pix_scale < 0.95 else int(_front_box)
        )

    # s42: depth-ordered edge layers in place of the halo fix and the front pass.
    if edge_layers == "on":
        _why = edge_layers_refusal(
            occlusion_compositing=occlusion_compositing, back_blend=back_blend,
            box_parity=box_parity, back_halo=back_halo, front_focus=_signed,
            peak_stamp=bright_stamp_gain is None)
        if _why is not None:
            raise ValueError(_why)
    # "auto": every lens, unless an explicit ``back_halo``, occlusion, a legacy
    # blend or fold mode asks for the 0.5.5 path.
    _layers_auto = edge_layers == "auto" and edge_layers_auto_acts(_halo_asked)
    if _layers_auto:
        _skip = edge_layers_auto_skip(linear_depth=_linear_depth, box_parity=box_parity,
                                      peak_stamp=bright_stamp_gain is None)
        if _skip is not None:
            _emit(on_progress, _skip)
        _layers_auto = _skip is None
    _cuts, _D_signed = [], None
    if _layers_auto or edge_layers == "on":
        from summicron.render import _layers

        # signed diopters behind the focus (< 0 in front): the side is the
        # front mask's float64 decision, never float32 round-off.
        _D_signed = (
            1.0 / float(object_distances_m[0])
            - 1.0 / np.maximum(np.asarray(
                z_t_signed if front_any else depth_m, dtype=np.float64), 1e-6)
        ).astype(np.float32)
        _D_signed = np.where(front_mask, np.minimum(_D_signed, 0),
                             np.maximum(_D_signed, 0)).astype(np.float32)
        if np.isfinite(_D_signed).all():
            _cuts = _layers.find_cuts(_D_signed)
    if _cuts:
        _memory_guard(
            H, W, int(kernels.shape[1]), on_progress=on_progress,
            kernel_size=scaled_ksize, n_radial=int(kernels.shape[0]),
            front_kernel_size=_front_scaled_guard,
            engine=_engine_eff, edge_layers=True,
            **({"wedge_blend": True} if wedge_blend == "linear" else {}),
        )
        _emit(on_progress, EDGE_LAYERS_LINE_ON.format(
            cuts=", ".join(f"{q:+.3f}" for q in _cuts)))
        z_t_signed = None
        output = _render_edge_layers(
            img_lin, _D_signed, _cuts, dmap=dmap, tensor=tensor,
            radial_frac_map=radial_frac_map, wedge_idx=wedge_idx,
            r_centers=r_centers, pix_scale=pix_scale, pad=pad,
            bright_thresh=bright_thresh,
            bright_pass_region_size=bright_pass_region_size,
            bright_pass_floor=bright_pass_floor,
            bright_pass_norm_pct=bright_pass_norm_pct,
            gain=float(bright_stamp_gain), stats=stats,
            on_progress=on_progress, cancel=cancel, engine=_engine_eff,
        )
        return _finalize_output(output, hdr_source)
    _D_signed = None
    if _too_strong:
        _emit(on_progress, BACK_HALO_NOTE_STRONG)

    def _guards(halo: bool, progress) -> None:
        # R-native-mem item 7: byte-budget guard (D is known; the "Memory
        # budget" line is routed through ``on_progress`` and silenced on the
        # CLI path so canonical-bench stdout, and therefore the G1 md5 pins,
        # are unchanged).
        _hk = {"engine": _engine_eff, "back_halo": True} if halo else {}
        _memory_guard(
            H, W, int(kernels.shape[1]),
            on_progress=progress,
            occlusion=(occlusion_compositing == "on"),
            kernel_size=scaled_ksize,
            n_radial=int(kernels.shape[0]),
            slab_batch_size=slab_batch_size,
            **{**_hk, **({"wedge_blend": True, "engine": _engine_eff}
                         if wedge_blend == "linear" and _engine_eff == "gpu" else {})},
        )
        # s35 A5 (E7): SECOND guard call with the new ``front`` phase, ONLY
        # when front.any() — a front-free render near the budget cannot newly
        # raise. The budget line is not re-emitted (on_progress stays None).
        if front_any:
            _memory_guard(
                H, W, int(kernels.shape[1]),
                on_progress=None,
                occlusion=(occlusion_compositing == "on"),
                kernel_size=scaled_ksize,
                n_radial=int(kernels.shape[0]),
                slab_batch_size=slab_batch_size,
                front_slabs=int(np.asarray(_front_block["kernels"]).shape[1]) + 1,
                front_kernel_size=_front_scaled_guard,
                **_hk,
                **({"wedge_blend": True}
                   if wedge_blend == "linear" and _engine_eff == "reference" else {}),
            )

    if _halo_mode == "auto":
        try:
            _guards(True, None)
            _halo_mode = "on"
        except MemoryBudgetError:
            _halo_mode = "off"
            _emit(on_progress, BACK_HALO_NOTE_GUARD)
    _guards(_halo_mode == "on", on_progress)
    _halo_on = _halo_mode == "on"
    if _halo_on:
        _emit(on_progress, BACK_HALO_NOTE_ON)

    # Mirror-pad image
    img_padded = np.pad(img_lin, ((pad, pad), (pad, pad), (0, 0)), mode="reflect")

    # P1.11 R1 fix-round 2: gate on luminance, not per-channel. Per-channel
    # thresholding splits channels independently → chromatic halos on warm
    # highlights (orange bloom on IMG_6915 umbrella canopy, hue shift on
    # skin highlights). Luminance gate + full-RGB split preserves chromaticity.
    # Pattern matches Frostbite SIGGRAPH 2014 / Nuke ZDefocus bloom.
    #
    # P1.11 R1-PATCH: soft-knee smoothstep over [T-K, T+K] replaces the hard
    # boolean. Hard boolean produced patchy umbrella-canopy output where
    # lum ≈ T ± natural variation caused adjacent pixels to flip between
    # peak-splat and L1 diffuse kernels (kernel-sum ratio ≈ 100×). Soft-knee
    # gives a C¹-continuous blend in the band and is bit-identical outside it.
    # K (smoothstep half-width) is now the module constant `_BRIGHT_KNEE = 0.20`
    # post-P1.10.2 Cut 3. See doc/plan/phase1/section11/locked-spec-R1-PATCH-softknee.md
    # and the SUPERSEDED memory `project_bright_knee_midtone_crush.md`.
    lum_padded = (
        0.2126 * img_padded[..., 0]
        + 0.7152 * img_padded[..., 1]
        + 0.0722 * img_padded[..., 2]
    )  # (H_pad, W_pad)
    # P1.10: region-aware bright-pass; bright_pass_region_size=0 is the
    # kill-switch and returns the bare smoothstep (bit-identical to pre-P1.10).
    bright_weight = _compute_region_aware_bright_weight(
        lum_padded, bright_thresh,
        bright_pass_region_size, bright_pass_floor, bright_pass_norm_pct,
    )
    bright_mask = bright_weight.astype(np.float32)[..., None]  # (H_pad, W_pad, 1)
    img_bright_padded = img_padded * bright_mask
    img_diffuse_padded = img_padded - img_bright_padded
    # R-native-mem item 5: dead after the bright/diffuse split (~3 padded planes).
    del lum_padded, bright_weight, bright_mask

    # R-perf-1 I3: hoist per-channel rfft2 of all 3 padded image buffers
    # to once-per-render. The scatter loops then route every
    # `fftconvolve(img, kernel, mode="same")` call through the hoisted
    # spectra (kernel-only rfft2 + multiply + irfft2). At 2048² on the
    # canonical bench this is the headline perf win. Memory cost: 9 ×
    # complex64 spectra at next_fast_len(H_pad+k-1, W_pad+k-1) shape;
    # ≈ 36 MB at 2048² (immaterial vs the 1.3 GB peak RSS budget).
    fft_state = (
        None if _engine_eff in ("tiled", "gpu")
        else _build_image_fft_state(
            img_padded, img_diffuse_padded, img_bright_padded, scaled_ksize
        )
    )

    # Layered gather is the SOLE rendering path (CLI-1a). R-native-mem item 5:
    # the four accumulators (output, output_bright, weight_sum,
    # delta_weight_sum) are allocated only by the helper that returns them;
    # the old pre-dispatch zeros were dead (both branches rebind all four from
    # the helper's tuple). weight_sum / delta_weight_sum track the is_delta
    # branch weight so the diffuse energy gate has the right denominator.
    active_slab_cap = None
    if occlusion_compositing == "on":
        # R-occlusion-layering ON branch — single dispatch to the parallel
        # _layered_composite() helper. The OFF path (the slab loop below) stays
        # byte-untouched, so G1 (canonical-bench md5) holds by code-path
        # isolation. round-2 fix: _layered_composite REUSES the extracted
        # _layered_gather_diffuse() for regime-a (literally the OFF code), so
        # where the selector s≈0 the ON diffuse == OFF diffuse to float
        # tolerance; only the regime-b premultiplied-OVER overlay is new. It
        # returns the s-blended diffuse + the OFF-verbatim bright buffer; the
        # caller recombines them at the unchanged bright-add below.
        from summicron.render._layered_composite import _layered_composite

        if _engine_note is not None:
            _emit(on_progress, _engine_note)
        object_distances_m = tensor.get("object_distances_m")
        slab_w = (
            compute_slab_weights_tent(depth_m, object_distances_m)
            if back_blend == "tent"
            else compute_slab_weights(depth_m, object_distances_m)
        )
        (
            output, output_bright, weight_sum, delta_weight_sum, acc_alpha
        ) = _layered_composite(
            depth_m=depth_m,
            slab_w=slab_w,
            object_distances_m=object_distances_m,
            defocus_map=dmap,
            img_lin=img_lin,
            img_padded=img_padded,
            img_diffuse_padded=img_diffuse_padded,
            img_bright_padded=img_bright_padded,
            kernels=kernels,
            defocus_ratios=defocus_ratios,
            radial_frac_map=radial_frac_map,
            r_centers=r_centers,
            wedge_idx=wedge_idx,
            kH=kH, kW=kW, pad=pad, pix_scale=pix_scale,
            scaled_ksize=scaled_ksize,
            H=H, W=W,
            fft_state=fft_state,
            slab_batch_size=slab_batch_size,
            cancel=cancel,
            on_progress=on_progress,
            bright_stamp_gain=bright_stamp_gain,
            active_slab_cap=active_slab_cap,
            **({"box_parity": box_parity} if box_parity != "legacy" else {}),
        )
        if stats is not None:
            stats["acc_alpha"] = acc_alpha
        _emit(
            on_progress,
            f"  occlusion-compositing: ON (premultiplied-alpha layered OVER), "
            f"D={slab_w.shape[0]}",
        )
    else:
        # Depth-layered gather (the LIVE OFF diffuse path). R-occlusion-layering
        # round-2: the entire P1.12 layered_gather assembly (slab-batching +
        # streaming holes-fill + per-batch GC) now lives in the extracted
        # _layered_gather_diffuse() helper so _layered_composite regime-a can
        # call the SAME code (probe-round-1 fix; see the helper docstring).
        # PURE EXTRACTION (pre-Q-b pin md5 38c75dd2... was the old pin; current is G1_MD5 in _bench.py).
        object_distances_m = tensor.get("object_distances_m")
        slab_w = (
            compute_slab_weights_tent(depth_m, object_distances_m)
            if back_blend == "tent"
            else compute_slab_weights(depth_m, object_distances_m)
        )
        if _engine_eff == "tiled":
            from summicron.render._engine_tiled import tiled_layered_gather

            _gather_fn = tiled_layered_gather
        elif _engine_eff == "gpu":
            from summicron.render._engine_gpu import gpu_layered_gather

            _gather_fn = gpu_layered_gather
        else:
            _gather_fn = _layered_gather_diffuse
        (
            output, output_bright, weight_sum, delta_weight_sum, acc_alpha
        ) = _gather_fn(
            depth_m=depth_m, slab_w=slab_w, img_lin=img_lin,
            img_padded=img_padded, img_diffuse_padded=img_diffuse_padded,
            img_bright_padded=img_bright_padded,
            kernels=kernels, defocus_ratios=defocus_ratios,
            radial_frac_map=radial_frac_map, r_centers=r_centers,
            wedge_idx=wedge_idx,
            kH=kH, kW=kW, pad=pad, pix_scale=pix_scale,
            scaled_ksize=scaled_ksize, H=H, W=W,
            fft_state=fft_state, slab_batch_size=slab_batch_size,
            on_progress=on_progress, cancel=cancel,
            emit_log=True, bright_stamp_gain=bright_stamp_gain,
            active_slab_cap=active_slab_cap,
            **({"box_parity": box_parity} if box_parity != "legacy" else {}),
            **({"src_mask": object_distances_m} if _halo_on else {}),
        )
        if stats is not None:
            stats["acc_alpha"] = acc_alpha
    _rss_mark("back_done")

    # P1.11 R1 (I7): bright-pass logging before α-blend.
    _bpp = 100.0 * float((img_bright_padded > 0.0).any(axis=-1).mean())
    if stats is not None:
        stats["bright_pixels_pct"] = _bpp
    _inp = float(img_lin.sum())
    _ber = float(output_bright.sum()) / _inp if _inp > 1e-6 else 0.0
    _emit(
        on_progress,
        f"  bright-pass: thresh={bright_thresh:g}, "
        f"region_size={int(bright_pass_region_size)}, "
        f"floor={float(bright_pass_floor):.3f}, "
        f"norm_pct={float(bright_pass_norm_pct):.2f}, "
        f"bright_pixels_pct={_bpp:.3f}%, bright_energy_ratio={_ber:.4f}",
    )

    # Combine diffuse + bright before gate checks.
    # P1.audit Item 5: assert→raise for output-quality gates → RuntimeError.
    output = output + output_bright
    # C7b: the bright accumulator and the two weight-sum planes are never
    # read again (the diffuse/bright combine above was their last use); free
    # them before the V2b / front phase instead of carrying ~5 planes.
    del output_bright, weight_sum, delta_weight_sum
    if np.any(np.isnan(output)):
        raise RuntimeError("Gate FAIL: NaN in output")
    if np.any(np.isinf(output)):
        raise RuntimeError("Gate FAIL: Inf in output")

    input_sum = float(img_lin.sum())
    if input_sum < 1e-6:
        # Trivially conserved: zero in, ~zero out
        pass
    else:
        # P1.12 R2: layered gather uses per-slab weighted sum composite. Use
        # the linear input (img_lin) as the denominator for energy
        # conservation. L1 kernels + partition-of-unity slab_w preserve
        # Σ energy under the composite.
        lin_sum = float(img_lin.sum())
        energy_ratio = float(output.sum()) / max(lin_sum, 1e-6)
        if not (0.85 <= energy_ratio <= 100.0):
            raise RuntimeError(
                f"Gate FAIL (layered): total energy ratio "
                f"{energy_ratio:.4f} outside [0.85, 100.0] "
                f"(linear/linear)"
            )

    # Center SSIM check (warning only)
    center_in = center_out = None  # C7b: views pin their base arrays
    if min(H, W) < 7:
        # Skip SSIM: skimage requires images >= 7x7 for default win_size
        pass
    else:
        try:
            from skimage.metrics import structural_similarity
            ch, cw = min(256, H), min(256, W)
            y0, x0 = (H - ch) // 2, (W - cw) // 2
            center_in = img_lin[y0:y0 + ch, x0:x0 + cw]
            center_out = output[y0:y0 + ch, x0:x0 + cw]
            ssim = structural_similarity(center_in, center_out, channel_axis=2, data_range=1.0)
            if ssim < 0.80:
                warnings.warn(f"Center SSIM {ssim:.3f} < 0.80")
            else:
                _emit(on_progress, f"  Center SSIM: {ssim:.3f} (PASS)")
        except ImportError:
            warnings.warn("skimage not available; skipping center SSIM check")
    # C7b: ``center_out`` is a view of the pre-snap ``output``; dropping it
    # lets that full-frame array die at the alpha-blend instead of living
    # through the V2b / front phase.
    del center_in, center_out

    # P1.12 R2 / TL REVISION 1: α-blend as post-layered IDENTITY SNAP.
    # Load-bearing for in-focus sharpness (G12 G_FACE_FALLOFF): at dmap≈0
    # the smoothstep POU spreads weight across ~4 non-identity bins; this
    # snap restores sharpness at the focal plane while preserving the
    # layered composite elsewhere. `output` here = diffuse + bright.
    if back_blend == "tent":
        # s37 B1 (R10.2): the knee is in diopters behind the focus (the first
        # traced node on a v3 tensor, 0.10 D otherwise), not on the label.
        knee_t, _knee_f_t = _tent_knees(tensor, object_distances_m)
        with np.errstate(divide="ignore", invalid="ignore"):
            _x_b = np.maximum(
                1.0 / float(object_distances_m[0])
                - 1.0 / np.maximum(np.asarray(depth_m, dtype=np.float64), 1e-6),
                0.0,
            )
        alpha = _tent_knee_alpha(_x_b, knee_t)
        del _x_b
    else:
        knee = D_KNEE_LAYERED
        alpha = (np.cos(0.5 * np.pi * np.minimum(dmap / knee, 1.0)) ** 2).astype(np.float32)
    output = alpha[:, :, None] * img_lin + (1.0 - alpha[:, :, None]) * output
    if np.any(np.isnan(output)):
        raise RuntimeError("Gate FAIL: NaN in layered output")
    if stats is not None:
        stats["alpha_mean"] = float(alpha.mean())
        if back_blend == "tent":
            stats["knee_ratio"] = None
            stats["knee_diopters"] = float(knee_t)
        else:
            stats["knee_ratio"] = float(knee)
        # Q-a: references only (no copy, no arithmetic) for the paired
        # quality gates; popped by _run_render_pipeline.
        stats["alpha"] = alpha
        stats["dmap"] = dmap
        stats["img_lin"] = img_lin
    if back_blend == "tent":
        _emit(on_progress, f"  α-blend: tent knee {knee_t:.4g} D, alpha_mean={float(alpha.mean()):.3f} (layered identity snap)")
    else:
        _emit(on_progress, f"  α-blend: D_KNEE_LAYERED={D_KNEE_LAYERED}, alpha_mean={float(alpha.mean()):.3f} (layered identity snap)")

    # --- s35 B3 (§2.1-2.8): the Tier B front-over composite. Branch-skipped
    # entirely when the switch is off, the tensor is v1, the mask is None or
    # empty — never skipped arithmetically (E4). Order (§2.1): the V2b behind
    # runs on the back-padded planes BEFORE they are deleted (§0 fact 11),
    # OFF only (V2b is not applied under ON, OB-4); then the front layers,
    # the B4 V2c inpaint gathers and the composite (V2 + V2c, t = max(0,
    # 1 - A_F) per the OB-11 spec default, continuous OB-10 ramp on the
    # inpaint coverage) on
    # the support S = dilate(front, max(pf, pb) + 1), copied outside it by
    # np.where; then the §2.6 gates, stats and the two lines. Beyond-node
    # pixels are clamped to the nearest front node here (Q3); the fraction is
    # reported by the pipeline's note line.
    if front_any:
        from summicron.render._front import (
            FrontPartition, _release_freed_memory, front_beyond,
            front_composite,
        )
        # C7b: free the load / back-phase freed pages before the front
        # phase allocates (best effort, macOS only; no value changes).
        _release_freed_memory()
        _fb_kernels = np.asarray(_front_block["kernels"], dtype=np.float32)
        if _fb_kernels.ndim != 4 or _fb_kernels.shape[0] != int(kernels.shape[0]):
            raise ValueError(
                f"front kernel block {_fb_kernels.shape} incompatible with the "
                f"back radial axis R={int(kernels.shape[0])}"
            )
        F_nodes = int(_fb_kernels.shape[1])
        od_front = np.asarray(_front_block["object_distances_m"], dtype=np.float64)
        lbl_front = np.asarray(_front_block["labels"], dtype=np.float64)
        if od_front.shape != (F_nodes,) or lbl_front.shape != (F_nodes,):
            raise ValueError(
                f"front node metadata lengths {od_front.shape}/{lbl_front.shape} "
                f"!= F = {F_nodes}"
            )
        focus_od = float(object_distances_m[0])
        od_f_wf = np.concatenate(([focus_od], od_front))  # [focus, f1..fF]
        # Q3 clamp-to-nearest-node for the partition (front_slab_weights
        # itself never clamps; beyond pixels arrive in its second return).
        zt_pre = np.minimum(z_t_signed, np.float32(focus_od)).astype(np.float32)
        # C7b: the first Q3 call only needs ``beyond`` (same validation,
        # same mask); the (F+1, H, W) weight stack is built once, below.
        beyond_f = front_beyond(zt_pre, front_mask, od_f_wf)
        # C7b: the partition ``w_f`` (13 planes at native) and ``alpha_f``
        # are built just before the composite (below), after the V2b gathers
        # and the release of the back planes: nothing in between reads them,
        # and every validation error they could raise is already raised by
        # the ``front_beyond`` call above (same inputs, same checks).
        # Supports (§2.4/§2.5): square 3x3 dilation. S (the composite) uses
        # max(pf, pb) + 1 — the max is kept even though the loader rule
        # Hf >= 183 gives pf >= pb at every scale (§0 fact 6); S_b (the V2b
        # band) uses pb + 1 and holds NON-FRONT pixels only.
        from scipy.ndimage import binary_dilation
        _front_box = int(_front_block["box"])
        front_k = (
            max(3, int(round(_front_box * pix_scale)) | 1)
            if pix_scale < 0.95 else _front_box
        )
        pf = front_k // 2
        pb = pad  # the back pass's own pad (scaled_ksize // 2)
        _struct3 = np.ones((3, 3), dtype=bool)
        S = binary_dilation(front_mask, structure=_struct3,
                            iterations=max(pf, pb) + 1)
        S_b = (binary_dilation(front_mask, structure=_struct3,
                               iterations=pb + 1) & ~front_mask)
        # V2b (§2.4): OFF only — under ON the behind is B unchanged (OB-4).
        # It runs on the padded back planes, so it sits BEFORE their deletion
        # (§0 fact 11); the planes stay alive only when front_any.
        # OB-3: alpha_f (and zt_w for the partition) are needed by V2b's
        # continuous mask, so they are built here, before the V2b gathers;
        # same expressions and bytes as the earlier C7b placement.
        zt_w = np.where(
            beyond_f, np.float32(float(od_front[-1])), zt_pre
        ).astype(np.float32)
        # Front dmap (Q2c-b, ray_kernel.front_labels_from_back_curve): the
        # BACK defocus curve evaluated at the pixel's |dD| = 1/z_t - 1/focus
        # — piecewise linear in |dD| over the back nodes, LINEARLY
        # EXTRAPOLATED beyond the farthest back node (the stored node labels
        # are that same curve at the node |dD|s, so nodes match exactly and
        # off-node values are the ruled ones). Interpolating in object-
        # distance space instead is wrong off-node (~1% at 0.15 D, lens 35).
        _od_b = np.asarray(object_distances_m, dtype=np.float64)
        _rat_b = np.asarray(defocus_ratios_axis, dtype=np.float64)
        _x_b = np.abs(1.0 / _od_b - 1.0 / focus_od)  # [0, back |dD|s] asc
        with np.errstate(divide="ignore", invalid="ignore"):
            _dp = np.maximum(
                1.0 / zt_w.astype(np.float64) - 1.0 / focus_od, 0.0
            )
        dmap_f = np.interp(_dp, _x_b, _rat_b)
        _over = _dp > _x_b[-1]
        if _over.any():
            _slope = ((_rat_b[-1] - _rat_b[-2])
                      / (_x_b[-1] - _x_b[-2]))
            dmap_f = dmap_f.copy()
            dmap_f[_over] = _rat_b[-1] + (_dp[_over] - _x_b[-1]) * _slope
        dmap_f = dmap_f.astype(np.float32)
        if back_blend == "tent":
            # s37 B1 (R10.2): front knee in diopters on the existing float64
            # ``_dp`` (the first traced front node on a v3 tensor, else 0.10 D).
            _kb_t, knee_f_t = _tent_knees(tensor, object_distances_m, od_f_wf)
            alpha_f = _tent_knee_alpha(_dp, knee_f_t)
        else:
            alpha_f = (np.cos(0.5 * np.pi * np.minimum(
                dmap_f / D_KNEE_LAYERED, 1.0)) ** 2).astype(np.float32)
        # C7 (native front-phase memory): the Q3/dmap temporaries are dead
        # once alpha_f exists (five float32/float64 planes at native).
        del zt_pre, beyond_f, dmap_f, _dp, z_t_signed
        # Native memory (RULINGS 2026-12-02): the float64 dmap temporaries
        # just died; hand their pages back before V2b allocates (no values).
        del _over
        _release_freed_memory()

        # Native memory (RULINGS 2026-12-02): hand the three padded planes
        # to V2b through a holder so render() keeps no reference of its own
        # (V2b's gathers read only its masked copies; nothing after V2b reads
        # the planes, E7 hygiene below).
        _v2b_pads = [img_padded, img_diffuse_padded, img_bright_padded]
        del img_padded, img_diffuse_padded, img_bright_padded
        B_m = None
        if occlusion_compositing != "on":
            # C2 / C3 (locked-spec-s35-engines.md §2.1): for the TILED and
            # the GPU engine the V2b back-geometry gathers run on the
            # engine's own gather, with no full-frame hoisted spectra (§2.5:
            # engines never build _build_image_fft_state). The reference
            # keeps C1's arguments exactly: gather_fn=None resolved at CALL
            # time to the module attribute _layered_gather_diffuse (so the
            # spies and monkeypatches still reach V2b), hoisted spectra on
            # the reference only.
            _v2b_gather = None
            _v2b_hoist = (_engine_eff == "reference")
            if _engine_eff == "tiled":
                from summicron.render._engine_tiled import (
                    tiled_layered_gather,
                )

                _v2b_gather = tiled_layered_gather
                _v2b_hoist = False
            elif _engine_eff == "gpu":
                from summicron.render._engine_gpu import (
                    gpu_layered_gather,
                )

                _v2b_gather = gpu_layered_gather
                _v2b_hoist = False
            # C7b: the back pass's hoisted spectra (9 per-channel rfft2
            # planes, ~1 GiB at native on the reference engine) are dead:
            # _v2b_behind takes no fft_state and builds its own.
            fft_state = None
            B_m = _v2b_behind(
                img_padded=_v2b_pads.pop(0),
                img_diffuse_padded=_v2b_pads.pop(0),
                img_bright_padded=_v2b_pads.pop(0), front_mask=front_mask,
                depth_m=depth_m, slab_w=slab_w, kernels=kernels,
                defocus_ratios=defocus_ratios,
                radial_frac_map=radial_frac_map, r_centers=r_centers,
                wedge_idx=wedge_idx, kH=kH, kW=kW, pad=pad,
                pix_scale=pix_scale, scaled_ksize=scaled_ksize,
                H=H, W=W, img_lin=img_lin, alpha=alpha,
                slab_batch_size=slab_batch_size,
                bright_stamp_gain=bright_stamp_gain, cancel=cancel,
                a_f=alpha_f,
                # C2 (locked-spec-s35-engines.md §2.1): the gather and the
                # hoisted spectra were picked from `_engine_eff` just above
                # (tiled -> the tiled gather, no hoisted spectra; reference
                # -> None resolved at call time to the module attribute,
                # hoisted spectra).
                gather_fn=_v2b_gather,
                hoisted_spectra=_v2b_hoist,
                **({"box_parity": box_parity}
                   if box_parity != "legacy" else {}),
                **({"src_mask": object_distances_m} if _halo_on else {}),
            )
            _rss_mark("v2b_done")
        # E7 hygiene: the back pass's padded planes and FFT spectra are dead
        # by here (the bright-percent stat and the V2b gathers were their last
        # uses), so the true peak is not back planes + front planes. The
        # front-only locals keep the folded path byte-identical (branch).
        del _v2b_pads, fft_state
        # C7 (native front-phase memory): slab_w is D full planes (~1 GiB
        # at native); the V2b gathers above were its last readers (the
        # back pass consumed it before the snap) — free it before the
        # front composite allocates anything.
        del slab_w
        _release_freed_memory()  # C7b: the V2b planes just died
        # Native memory (RULINGS 2026-12-02, DC-17 item 5 option B): the
        # partition keeps ONE (H, W) row resident instead of the (F+1, H, W)
        # stack (13 planes, ~1.2 GiB at native); row j has exactly the bytes
        # of front_slab_weights(...)[0][j]. It holds its own copy of the
        # clamped distances, so zt_w dies here.
        if back_blend == "tent":
            from summicron.render._front import TentFrontPartition

            w_f = TentFrontPartition(zt_w, front_mask, od_f_wf)
        else:
            w_f = FrontPartition(zt_w, front_mask, od_f_wf)
        del zt_w
        # C7b: the front partition stays here (after the V2b gathers and the
        # release of the back planes); dmap / alpha are built before V2b
        # since OB-3. All are pure functions of z_t_signed and the front mask.
        fr = front_composite(
            front_mask=front_mask, img_lin=img_lin, back_out=output,
            a_f=alpha_f, w_f=w_f, front_block=_front_block,
            B_m=B_m, S_b=S_b, S=S,
            radial_frac_map=radial_frac_map, r_centers=r_centers,
            wedge_idx=wedge_idx, pix_scale=pix_scale, H=H, W=W,
            bright_thresh=bright_thresh,
            bright_pass_region_size=bright_pass_region_size,
            bright_pass_floor=bright_pass_floor,
            bright_pass_norm_pct=bright_pass_norm_pct,
            bright_stamp_gain=bright_stamp_gain,
            cancel=cancel,
            # C2 / C3 (locked-spec-s35-engines.md §2.1): the call site picks
            # the executor from `_engine_eff`: tiled -> the tiled Route-A
            # executor, gpu -> the gpu Route-A executor below; reference ->
            # None, which _front.front_composite resolves at CALL time to
            # the module attribute reference_executor, today's calls
            # verbatim.
            executor=(_tiled_front_executor if _engine_eff == "tiled"
                      else _gpu_front_executor if _engine_eff == "gpu"
                      else None),
            **({"box_parity": box_parity} if box_parity != "legacy" else {}),
        )
        output = fr["out"]
        active_f = int(fr["active_front_slabs"])
        front_k = int(fr["front_scaled"])
        A_F = fr["A_F"]
        den = fr["den"]
        # --- gates after the composite (§2.6; the divisions are new in B3) --
        if np.any(np.isnan(output)):
            raise RuntimeError("Gate FAIL: NaN in front composite")
        if np.any(np.isinf(output)):
            raise RuntimeError("Gate FAIL: Inf in front composite")
        # FFT round-off leaves about -1e-7 on dark pixels (measured -1.07e-7
        # at max 0.80), so the gate floor is rtol 1e-6 of the output scale,
        # not an exact 0 (DEVIATION from spec 2.6, recorded in the report).
        _neg_floor = -1e-6 * max(1.0, float(output.max()))
        _neg_px = ((output < _neg_floor).any(axis=-1) & S
                   & (fr["B_prime"] >= 0.0).all(axis=-1))
        if np.any(_neg_px):
            raise RuntimeError("Gate FAIL: negative front composite")
        # §2.6, unconditional: ratio = sum(out) / sum(img_lin) is gated
        # ALWAYS (no zero-input exemption — an all-zero image yields
        # inf/nan, which is outside [0.85, 100.0] and raises).
        _fp_input_sum = float(img_lin.sum())
        _fp_out_sum = float(output.sum())
        if _fp_input_sum > 0.0:
            _front_energy_ratio = _fp_out_sum / _fp_input_sum
        elif _fp_out_sum > 0.0:
            _front_energy_ratio = float("inf")
        else:
            _front_energy_ratio = float("nan")
        if not (0.85 <= _front_energy_ratio <= 100.0):
            raise RuntimeError(
                f"Gate FAIL (front composite): total energy ratio "
                f"{_front_energy_ratio:.4f} outside [0.85, 100.0]"
            )
        # --- stats (§2.6; stats keys only, never stdout) ---------------------
        if stats is not None:
            stats["front_px"] = int(front_mask.sum())
            stats["front_support_px"] = int(S.sum())
            stats["front_coverage_min"] = float(A_F[front_mask].min())
            stats["front_coverage_max"] = float(A_F[S].max())
            stats["front_den_min"] = float(den[S].min())
            stats["front_out_min"] = float(output[S].min())
            stats["front_energy_ratio"] = _front_energy_ratio
        _emit(
            on_progress,
            f"  front-pass: active_front_slabs={active_f}/{F_nodes}, "
            f"K={int(front_k)}",
        )
        # ONE new line directly after the front-pass line (§2.7), only when
        # front_any; no other line, no warning, no stderr (E6/G-B9).
        _n_fpx = int(front_mask.sum())
        _emit(
            on_progress,
            f"  front-composite: front_px="
            f"{100.0 * _n_fpx / (H * W):.3f}%, "
            f"front_slabs={active_f}/{F_nodes}, "
            f"coverage_min={float(A_F[front_mask].min()):.4f}, "
            f"front_energy_ratio={_front_energy_ratio:.4f}",
        )
        # C7 (native front-phase memory): the composite intermediates (C_F,
        # B_prime, B_i, cov_i, bc, den — thirteen planes at native) are all
        # consumed by the gates/stats/lines above; free them and the dead
        # front-phase locals before output_linear is copied.
        del fr, A_F, den, B_m, w_f, alpha_f, S, S_b, _fb_kernels

    if _halo_on:
        # s40 H-c: the depth-scaled spill taper on the final linear output
        # (after the front composite and the bright add, before tonemap).
        output = _halo.spill_taper(
            output, depth_m, front_mask if front_any else None,
            float(object_distances_m[0]),
            _halo_slope * max(H, W) / 2048.0,
        )
        _rss_mark("taper_done")

    return _finalize_output(output, hdr_source)


def _finalize_output(output: np.ndarray, hdr_source: str):
    """``render()``'s return value from the final linear output."""
    output_linear = output.copy()

    # Step 7: finalize. HDR path skips clip/gamma/uint8 — tonemap happens in
    # main() AFTER render() returns (load-bearing per locked spec §3; see
    # doc/plan/phase1/section8/locked-spec-hdr-access.md).
    if hdr_source != "none":
        return output_linear, output_linear

    output = np.clip(output, 0.0, 1.0)
    output_srgb = linear_to_srgb(output)
    output_u8 = np.clip(output_srgb * 255.0, 0, 255).astype(np.uint8)

    return output_u8, output_linear


def _render_edge_layers(
    img_lin, D, cuts, *, dmap, tensor, radial_frac_map, wedge_idx, r_centers,
    pix_scale, pad, bright_thresh, bright_pass_region_size, bright_pass_floor,
    bright_pass_norm_pct, gain, stats, on_progress, cancel, engine,
) -> np.ndarray:
    """s42: ``render()``'s edge-layer path: bright weight, layers, gates, stats.

    Of today's gates the kernel-L1, finite and total-energy gates apply (low
    energy only warns here). The
    negative-front-composite gate does not (no coverage division here), and the
    centre SSIM warning is skipped (it compares the pre-snap output, which the
    layers do not have). Returns the linear (H, W, 3) output.
    """
    from summicron.render import _layers

    layers_gather = None                    # tiled
    ops = _layers.CPU
    if engine == "reference":
        layers_gather = _reference_layers_gather
    elif engine == "gpu":
        from summicron.render._engine_gpu import gpu_layers_gather as layers_gather
        from summicron.render._layers_mlx import MlxOps
        ops = MlxOps()
    H, W = D.shape
    lum = (0.2126 * img_lin[..., 0] + 0.7152 * img_lin[..., 1]
           + 0.0722 * img_lin[..., 2])
    bright_weight = _compute_region_aware_bright_weight(
        np.pad(lum, pad, mode="reflect"), bright_thresh,
        bright_pass_region_size, bright_pass_floor, bright_pass_norm_pct,
    )[pad:pad + H, pad:pad + W].astype(np.float32)
    del lum
    bpp = 100.0 * float(((bright_weight > 0) & (img_lin > 0).any(axis=-1)).mean())
    output, _ = _layers.render_layered(
        img_lin, D, cuts, bright_weight=bright_weight,
        bright_thresh=bright_thresh, gain=gain, tensor=tensor,
        radial_frac_map=radial_frac_map, r_centers=r_centers,
        wedge_idx=wedge_idx, pix_scale=pix_scale,
        cancel=cancel, on_progress=on_progress, gather=layers_gather, ops=ops,
    )
    del bright_weight
    _emit(
        on_progress,
        f"  bright-pass: thresh={bright_thresh:g}, "
        f"region_size={int(bright_pass_region_size)}, "
        f"floor={float(bright_pass_floor):.3f}, "
        f"norm_pct={float(bright_pass_norm_pct):.2f}, "
        f"bright_pixels_pct={bpp:.3f}%",
    )
    if not np.isfinite(output).all():
        raise RuntimeError("Gate FAIL: NaN/Inf in layered output")
    input_sum = float(img_lin.sum())
    if input_sum >= 1e-6:
        ratio = float(output.sum()) / input_sum
        if ratio > 100.0:
            raise RuntimeError(
                f"Gate FAIL (edge layers): total energy ratio {ratio:.4f} "
                f"above 100.0"
            )
        if ratio < 0.85:    # real in a dark scene with a bright line beside a near object
            _emit(on_progress, f"Warning: edge_layers total energy ratio {ratio:.4f} "
                               f"is below 0.85")
    if stats is not None:
        alpha = _tent_knee_alpha(np.abs(D), _layers.SNAP_KNEE_D)
        stats["bright_pixels_pct"] = bpp
        stats["acc_alpha"] = np.ones((H, W), dtype=np.float32)
        stats["alpha_mean"] = float(alpha.mean())
        stats["knee_ratio"] = None
        stats["knee_diopters"] = float(_layers.SNAP_KNEE_D)
        stats["alpha"] = alpha
        stats["dmap"] = dmap
        stats["img_lin"] = img_lin
    return output


# ---------------------------------------------------------------------------
# Save
# ---------------------------------------------------------------------------

def save_results(output_u8: np.ndarray, input_stem: str, out_dir: Path,
                  depth_scale: float = 1.0,
                  downres: int | None = None,
                  name_suffix: str = "") -> Path:
    """Save rendered image as JPEG (q95) and PNG; returns the JPEG path."""
    from PIL import Image

    out_dir.mkdir(parents=True, exist_ok=True)
    img = Image.fromarray(output_u8, mode="RGB")

    downres_tag = f"_r{downres}" if downres is not None else ""
    suffix = (f"_ds{depth_scale}" if depth_scale != 1.0 else "") + name_suffix
    jpg_path = out_dir / f"{input_stem}{downres_tag}_rendered{suffix}.jpg"
    png_path = out_dir / f"{input_stem}{downres_tag}_rendered{suffix}.png"

    img.save(str(jpg_path), "JPEG", quality=95)
    img.save(str(png_path), "PNG")
    print(f"  Saved: {jpg_path}")
    print(f"  Saved: {png_path}")
    return jpg_path


# ---------------------------------------------------------------------------
# CLI — argparse builder + thin shim + lifted render pipeline (P1.audit Item 3)
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    """Construct the convolve.py CLI parser.

    Lifted out of ``main()`` in P1.audit Item 3 so the GUI / tests can
    introspect flags without exec-side effects. CLI-1a C3: every flag is
    installed by the stdlib-only ``_render_args.add_render_arguments``,
    shared with the ``isummicron render`` subparser.
    """
    from summicron.render._render_args import add_render_arguments

    parser = argparse.ArgumentParser(
        description="Bin-and-convolve renderer: apply 4D PSF tensor to an image"
    )
    add_render_arguments(parser)
    return parser


def _validate_args(args: argparse.Namespace, parser: argparse.ArgumentParser) -> None:
    """Argparse-time validation lifted from the original ``main()`` body.

    Calls ``parser.error()`` (exit 2) on any invalid flag so the CLI
    surface stays unchanged. The invariants themselves live in
    ``RenderOptions.__post_init__`` (and ``api._check_platform`` for the
    macOS preflight); this function only converts their ``ValueError`` into
    an argparse error. GUI/in-process callers construct ``RenderOptions``
    directly and get the same ``ValueError``.
    """
    from summicron.render.api import RenderOptions, _check_platform

    for _dest, _flag in (
        ("_removed_kernel_family", "--kernel-family"),
        ("_removed_lens_aperture_mm", "--lens-aperture-mm"),
        ("_removed_psf_norm", "--psf-norm"),
    ):
        if hasattr(args, _dest):
            _why = (
                "PSFs are always L1-normalised"
                if _flag == "--psf-norm"
                else "the only PSF source is the ray-traced lens tensor "
                f"(use --lens {'|'.join(_art.LENS_ARTIFACTS)} or --tensor PATH)"
            )
            parser.exit(
                2,
                f"render: {_flag} was removed in 0.5.0; {_why}. "
                "See 'Migrating to 0.5.0' in CHANGELOG.md.\n",
            )
    if getattr(args, "lens", None) not in (None, *_art.LENS_ARTIFACTS):
        parser.exit(2, f"render: unknown --lens {args.lens!r}; choose one of {', '.join(_art.LENS_ARTIFACTS)}\n")
    if getattr(args, "lens", None) is not None and getattr(args, "tensor", None) is not None:
        parser.exit(2, "render: --lens and --tensor are mutually exclusive\n")
    try:
        _check_platform(getattr(args, "hdr_source", "none"))
        RenderOptions.from_argparse(args)
    except ValueError as e:
        parser.error(str(e))


def _monocular_depth(image_srgb, load_depth_model, estimate_depth, *, fallback):
    """Relative [0, 1] monocular depth (FAR_M = 1.0), with the one-line
    error contract: any ``Exception`` from the model load/inference (missing
    ``[depth]`` extra, offline HF) becomes a ``ValueError`` naming the fix."""
    try:
        bundle = load_depth_model(device="mps")
        depth_01 = estimate_depth(image_srgb, bundle)
    except Exception as exc:
        if isinstance(exc, (NotImplementedError, RecursionError)):
            raise
        cause = f"{type(exc).__name__}: {' '.join(str(exc).split())}"
        lead = (
            "image has no LiDAR depth; monocular fallback failed"
            if fallback else "monocular depth failed"
        )
        raise ValueError(
            f"{lead}: {cause} (use a Portrait HEIC with --depth-source "
            "lidar, or pip install isummicron[depth] and allow the model "
            "download)"
        ) from exc
    FAR_M = 1.0
    return (depth_01 * FAR_M).astype(np.float32)


def _load_sdr_base_linear(image_path, downres) -> np.ndarray:
    """The SDR base of ``--tonemap input-lut``: sRGB load, optional downres,
    byte scaling guard, linearisation. Pure; runs on the calling thread (the
    pipeline may prefetch it on a worker, S33 WP5)."""
    sdr_base = load_image(image_path)
    if downres is not None:
        sdr_base = downres_array(sdr_base, downres)
    sdr_base = sdr_base.astype(np.float32)
    if float(sdr_base.max()) > 1.5:
        sdr_base = sdr_base / 255.0
    return srgb_to_linear(sdr_base)


def _front_beyond_slab(z_t, front, focus_od, od_front):
    """The Q3 clamp set the front pass ACTUALLY clamps (spec Q3).

    The front pass drives its clamp from ``front_slab_weights``' ``beyond``
    (``c > grid[-1]`` on the float32 ``z_t`` after the caller's
    ``np.minimum(z_t, focus)``; ``_front``). This reproduces that predicate
    bit-for-bit (float32 negation is exact, so ``-zt > -odf[-1]`` is
    ``zt < odf[-1]``), so the printed fraction equals the clamped set — the
    leaf's float64 ``gain*dp_s > max(nodes)`` can disagree at the last ulp
    (a pixel whose ``z_t`` collapses onto the last node is not clamped).
    """
    zt = np.minimum(
        np.asarray(z_t, dtype=np.float32), np.float32(float(focus_od))
    )
    odf = np.asarray(od_front, dtype=np.float32)
    return np.asarray(front, dtype=bool) & (zt < odf[-1])


def _emit_front_lookup(on_progress, *, z_t, front, beyond, focus_m, nodes):
    """s35 A5 (E6/Q3): the ``front-focus:`` lookup line after the diopter:/
    linear line, plus the separate Q3 clamp note when beyond pixels exist.

    Front-free scenes print NOTHING new (E6). The masks are the float64-sign
    ones from the signed leaf functions (E2); this helper only formats —
    ``max_dp`` is recovered from the signed z_t, the fractions are pixel
    counts. The Q3 treatment (clamp to the largest front node) is applied by
    the front pass in ``render``; the note states the clamped fraction.
    """
    front = np.asarray(front, dtype=bool)
    n_px = int(front.sum())
    if not n_px:
        return
    # Front-side offset in float64: the signed leaf maps every front pixel to
    # z_t = 1/(1/focus + gain*dp_s), so 1/z_t - 1/focus == gain*dp_s >= 0
    # (the leaf's own stats["max_dp"]).
    z64 = np.asarray(z_t, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        dp = 1.0 / np.maximum(z64, 1e-9) - 1.0 / float(focus_m)
    max_dp = float(np.nanmax(dp[front]))
    n_bey = int(np.asarray(beyond, dtype=bool).sum())
    _emit(
        on_progress,
        f"  front-focus: signed (schema 2.0), front_px={n_px} "
        f"({100.0 * n_px / front.size:.3f}%), max_dp={max_dp:.3f} D, "
        f"front_nodes={int(len(nodes))}, "
        f"beyond_nearest_node={100.0 * n_bey / n_px:.3f}%",
    )
    if n_bey:
        _emit(
            on_progress,
            f"  note: {n_bey} front px ({100.0 * n_bey / n_px:.3f}% of "
            f"front px) are nearer than the nearest front node "
            f"({float(np.max(nodes)):.3f} D) and are clamped to it",
        )


def _run_render_pipeline(
    opts,
    *,
    on_progress: _OnProgress = None,
    cancel: threading.Event | None = None,
    _eval_sink: dict | None = None,
):
    """Execute the v0 render pipeline against a :class:`RenderOptions`.

    P1.audit Item 3: lifted from the original ``main()`` body as a pure
    refactor. ``on_progress=None`` (CLI default) routes status emits
    through ``print()`` so stdout is byte-identical to the pre-refactor
    path; the current bench pin is G1_MD5 (_bench.py; ``38c75dd2…`` was the pre-Q-b pin, no longer reproducible). Returns a
    provisional :class:`~summicron.render.api.RenderResult` whose
    ``elapsed_s`` is 0.0 — the public :func:`render_image` wrapper in
    ``api.py`` overwrites that with the real wall time.

    Cooperative cancellation via ``cancel`` is forwarded into
    :func:`render` (slab-loop checkpoints).
    """
    # Local import keeps the dataclass module out of the hot CLI path.
    from summicron.render.api import RenderDiagnostics, RenderResult

    image_path = Path(opts.image_path)
    from summicron.render._resolve import DEFAULT_BRIGHT_STAMP_GAIN, resolve_stamp
    fam = resolve_stamp(opts)
    tensor_path = Path(opts.tensor_path) if opts.tensor_path is not None else None
    if tensor_path is None:
        # Wheel-shipped tensor for the selected lens (default 35).
        tensor_path = _art.default_tensor_path(opts.lens or _art.DEFAULT_LENS)
    elif not tensor_path.is_file():
        raise FileNotFoundError(
            f"tensor not found: {tensor_path} (bundled tensors changed in "
            "0.5.0; see 'Migrating to 0.5.0' in CHANGELOG.md)"
        )
    out_dir = Path(opts.out_dir) if opts.out_dir is not None else (
        Path.cwd() / "runs" / "render"
    )
    depth_scale = float(opts.depth_scale)
    warnings_collected: list[str] = []

    # Rev 3: resolve --hdr-source auto once, before the image load.
    from summicron.render import _hdr_detect as _hl
    from summicron.render._resolve import resolve_hdr_source
    hdr_src, _hdr_note = resolve_hdr_source(
        opts.hdr_source,
        loader_available=(
            opts.hdr_source != "auto" or _hl.macos_hdr_loader_available()
        ),
        has_hdr_data=(
            opts.hdr_source != "auto" or _hl.has_hdr_gainmap(image_path)
        ),
    )
    _hdr_loaded = None
    _announced = False
    if hdr_src == "macos" and opts.hdr_source == "auto":
        # find_spec can say yes while the import is broken (bad pyobjc).
        _emit(on_progress, f"Loading image: {image_path}")
        _announced = True
        try:
            from summicron.io.hdr_load_macos import load_hdr_heic
            _hdr_loaded = load_hdr_heic(image_path)
        except ImportError as _e:
            hdr_src = "none"
            _hdr_note = (
                "note: hdr_source auto -> none "
                f"(HDR loader import failed: {_e})"
            )
    if hdr_src == "none" and opts.hdr_source == "auto":
        _why = (_hdr_note or "").partition("(")[2].rpartition(")")[0]
        if opts.tonemap == "input-lut":
            raise ValueError(
                "--tonemap input-lut needs an HDR input: --hdr-source auto "
                f"resolved to none ({_why}); pass a gain-map HEIC on macOS"
            )
        if opts.shadow_match_mode == "on":
            raise ValueError(
                "--shadow-match-mode on needs an HDR input: --hdr-source auto "
                f"resolved to none ({_why}); pass a gain-map HEIC on macOS"
            )
    if _hdr_note is not None:
        _emit(on_progress, _hdr_note)

    if _hdr_loaded is not None:
        image_srgb = _hdr_loaded
    else:
        if not _announced:
            _emit(on_progress, f"Loading image: {image_path}")
        if hdr_src == "macos":
            from summicron.io.hdr_load_macos import load_hdr_heic
            image_srgb = load_hdr_heic(image_path)
        else:
            image_srgb = load_image(image_path)

    # P1.13 K11 LDR-ref capture (see original main() comment).
    ldr_ref_linear = None
    if opts.shadow_match_mode == "on":
        if hdr_src == "macos":
            ldr_srgb = load_image(image_path)
            ldr_ref_linear = srgb_to_linear(ldr_srgb)
        else:
            ldr_ref_linear = srgb_to_linear(image_srgb)

    if opts.downres is not None:
        orig_h, orig_w = image_srgb.shape[:2]
        image_srgb = downres_array(image_srgb, opts.downres)
        new_h, new_w = image_srgb.shape[:2]
        if (new_h, new_w) != (orig_h, orig_w):
            _emit(on_progress, f"Downres: {orig_h}x{orig_w} -> {new_h}x{new_w}")
        if ldr_ref_linear is not None and ldr_ref_linear.shape[:2] != (
            new_h,
            new_w,
        ):
            ldr_ref_linear = downres_array(ldr_ref_linear, opts.downres)

    # S33 WP5: the input-lut SDR base does not depend on depth or the mode
    # resolution, so decode it on a worker while those run. Started only when
    # ``resolve_auto`` will pick input-lut (explicit, or auto with finite HDR
    # headroom and no shadow match), so the ci path still does no second load.
    # The result is identical to the inline path; a failed prefetch surfaces
    # only where the inline path would have raised it.
    _sdr_ex = _sdr_fut = None
    if hdr_src == "macos" and (
        opts.tonemap == "input-lut"
        or (
            opts.tonemap == "auto"
            and opts.shadow_match_mode != "on"
            and bool(np.isfinite(image_srgb).all())
            and float(image_srgb.max()) > 1.001
        )
    ):
        from concurrent.futures import ThreadPoolExecutor
        _sdr_ex = ThreadPoolExecutor(max_workers=1)
        _sdr_fut = _sdr_ex.submit(
            _load_sdr_base_linear, image_path, opts.downres
        )

    def _resolve_focus_target(tensor):
        focus_target_m = opts.focus_target_m
        if focus_target_m is None:
            focus_target_m = (
                tensor["focus_distance_m"]
                if tensor["focus_distance_m"] is not None
                else 0.7
            )
        elif (
            tensor["focus_distance_m"] is not None
            and focus_target_m != tensor["focus_distance_m"]
        ):
            msg = (
                f"Warning: --focus-target-m={focus_target_m} != tensor "
                f"focus_distance_m={tensor['focus_distance_m']}; "
                "subject may not be sharp"
            )
            _emit(on_progress, msg)
            warnings_collected.append(msg)
        return focus_target_m

    if opts.tensor_path is not None:
        data = tensor_path.read_bytes()  # the ONLY read for sha / name / scale facts
        tensor_sha = hashlib.sha256(data).hexdigest()
        facts = _npz_facts(data)
        tensor_name = _sanitise_name(facts.get("lens_name") or tensor_path.stem)
        _emit(on_progress, f"Loading tensor: {tensor_path} (name={tensor_name}, sha256={tensor_sha[:8]})")
    else:
        _emit(on_progress, f"Loading tensor: {tensor_path}")
    tensor = load_tensor(tensor_path)
    _pin_id, _sg = _shipped_id(opts, tensor_path), tensor.get("signed")
    if _pin_id is not None:
        if _sg is None:
            raise ValueError(f"shipped lens {_pin_id} is not a schema 2.0 tensor; reinstall isummicron")
        for _pins, _key in ((_art.KERNELS_SHA256, "kernels_sha256"),
                            (_art.KERNELS_FRONT_SHA256, "kernels_front_sha256")):
            if _pin_id not in _pins:
                raise ValueError(f"shipped lens {_pin_id} has no pin; reinstall isummicron")
            if _pins[_pin_id] != _sg[_key]:
                raise ValueError(f"shipped lens {_pin_id} tensor fails its pin; reinstall isummicron")
    if opts.tensor_path is not None:
        _check_tensor_scale(facts, tensor_name)
    _msg = _scale_guard.refusal(
        image_srgb.shape[0], image_srgb.shape[1],
        tensor.get("corpus_ref_long_edge"), tensor.get("pitch_mult", 1),
    )
    if _msg is not None:
        if _sdr_ex is not None:
            _sdr_ex.shutdown(wait=False)
        raise ValueError(_msg)
    focus_target_m = _resolve_focus_target(tensor)

    # s35 A5: the fixed front switch (API only, default False), resolved
    # purely. "signed" requires schema 2.0 AND the front block from
    # load_tensor's v2 branch; every other combination keeps today's folded
    # lookup byte-for-byte. front_mask (E2, float64 sign) is produced by the
    # signed leaf functions below and stays None on the folded path.
    from summicron.render._resolve import resolve_front
    _ff = getattr(opts, "front_focus", False)
    if not isinstance(_ff, bool):
        raise ValueError("front_focus must be a bool")
    _front_block_t = tensor.get("front")
    _side = resolve_front(
        _ff,
        tensor.get("schema_version", "1.0"),
    )
    if _front_block_t is None:
        _side = "folded"
        _front_nodes_dp = None
    else:
        _front_nodes_dp = np.asarray(
            _front_block_t["signed_diopters"], dtype=np.float64
        )
    if _ff and _front_block_t is None:
        _emit(on_progress, _U2_NOTE)
    front_mask = None
    _beyond_mask = None

    from summicron.depth.estimate import (
        extract_lidar_depth,
        apply_tap_focus_shift,
        load_depth_model,
        estimate_depth,
    )
    from summicron.render._resolve import resolve_auto
    H, W = image_srgb.shape[:2]
    depth_m = None
    if opts.depth_source in ("auto", "lidar"):
        _emit(on_progress, f"Extracting LiDAR depth (target={H}x{W})...")
        try:
            if opts.depth_guided in ("auto", "on"):
                depth_m = extract_lidar_depth(
                    image_path, target_hw=(H, W), depth_guided="on"
                )
            else:
                depth_m = extract_lidar_depth(image_path, target_hw=(H, W))
        except (TypeError, NotImplementedError, RecursionError):
            raise
        except Exception:
            # auto on a non-HEIC (PNG/JPEG) input: the HEIF opener fails, which
            # just means "no LiDAR". Real HEIC errors and explicit lidar raise.
            if opts.depth_source == "lidar" or image_path.suffix.lower() in (
                ".heic", ".heif"
            ):
                raise
            depth_m = None
    # tonemap auto needs the headroom of the loaded (post-downres) buffer.
    # Finite-only max: a +Inf pixel must not select input-lut (fit_input_tone
    # rejects non-finite data); any non-finite pixel resolves auto -> ci.
    hdr_nonfinite = False
    hdr_headroom = False
    if opts.tonemap == "auto" and hdr_src != "none":
        _fin = np.isfinite(image_srgb)
        hdr_nonfinite = not bool(_fin.all())
        hdr_headroom = (not hdr_nonfinite) and float(image_srgb.max()) > 1.001
        del _fin
    modes = resolve_auto(
        opts, has_lidar=depth_m is not None, hdr_headroom=hdr_headroom,
        hdr_source=hdr_src, nonfinite=hdr_nonfinite,
    )
    if getattr(opts, "edge_layers", "off") == "on" and modes.depth_mapping != "diopter":
        raise ValueError("edge_layers='on' requires the diopter depth mapping")
    for _note in modes.notes:
        _emit(on_progress, _note)
    for _w in modes.warnings:
        warnings.warn(_w, RuntimeWarning, stacklevel=2)
        _emit(on_progress, f"Warning: {_w}")
        warnings_collected.append(_w)
    if modes.any_auto:
        _emit(on_progress, modes.resolved_line())
    if depth_m is None:  # resolved monocular
        _emit(on_progress, f"Running Depth Anything V2 (target={H}x{W})...")
        depth_m = _monocular_depth(
            image_srgb, load_depth_model, estimate_depth,
            fallback=opts.depth_source == "auto",
        )
    focus_xy = tuple(opts.focus_xy) if opts.focus_xy is not None else None
    save_depth_scale = depth_scale
    name_suffix = "_gd" if modes.depth_guided == "on" else ""
    if modes.depth_mapping == "linear":
        depth_m_scaled = depth_m * depth_scale
        if _side == "signed":
            # s35 A5 (Q5): signed linear for BOTH depth sources. Back pixels
            # stay tobytes-equal to apply_tap_focus_shift; the wrapped
            # magnitude takes the front side (estimate.signed_tap_focus_shift).
            from summicron.depth.estimate import signed_tap_focus_shift
            depth_m_arr, front_mask, _beyond_mask, anchor_m = (
                signed_tap_focus_shift(
                    depth_m_scaled, focus_xy, focus_target_m,
                    front_nodes_dp=_front_nodes_dp,
                )
            )
        else:
            shifted_m, anchor_m = apply_tap_focus_shift(
                depth_m_scaled, focus_xy, focus_target_m
            )
            depth_m_arr = shifted_m
        _emit(
            on_progress,
            f"  raw_anchor_m={anchor_m/depth_scale:.4f} "
            f"scaled_anchor_m={anchor_m:.4f} "
            f"focus_target_m={focus_target_m:.4f}",
        )
        if _side == "signed":
            _emit_front_lookup(
                on_progress, z_t=depth_m_arr, front=front_mask,
                beyond=_front_beyond_slab(
                    depth_m_arr, front_mask,
                    tensor["object_distances_m"][0],
                    _front_block_t["object_distances_m"],
                ),
                focus_m=focus_target_m,
                nodes=_front_nodes_dp,
            )
    else:  # diopter: consumes UNSCALED metres (S1 spec 3.1/3.2)
        from summicron.depth.diopter import diopter_equivalent_depth

        if depth_scale != 1.0:
            _msg = (
                f"--depth-scale {depth_scale} is ignored with --depth-mapping "
                "diopter (diopter consumes unscaled metres)"
            )
            warnings.warn(_msg, RuntimeWarning, stacklevel=2)
            _emit(on_progress, f"Warning: {_msg}")
            warnings_collected.append(_msg)
        save_depth_scale = 1.0
        _, anchor_m = apply_tap_focus_shift(depth_m, focus_xy, focus_target_m)
        od = tensor["object_distances_m"]
        if focus_target_m >= float(od[-1]):
            raise ValueError(
                f"--focus-target-m {focus_target_m:g} must be < the tensor's far "
                f"end {float(od[-1]):g} m under --depth-mapping diopter"
            )
        _gain_note = ""
        if opts.depth_gain == "auto":
            # Ray-traced tensors are physically sized: gain 1.0.
            g = 1.0
            _gain_note = " (physical)"
        else:
            g = float(opts.depth_gain)
        if _side == "signed":
            # s35 A5 (E2): side decided in float64 by signed_equivalent_depth;
            # back/focus/NaN pixels are tobytes-equal to today's call.
            from summicron.depth.diopter import signed_equivalent_depth
            depth_m_arr, front_mask, _beyond_mask, _fstats = (
                signed_equivalent_depth(
                    depth_m, anchor_m, gain=g, z_focus=focus_target_m,
                    z_far=float(od[-1]), front_nodes_dp=_front_nodes_dp,
                )
            )
        else:
            depth_m_arr = diopter_equivalent_depth(
                depth_m, anchor_m, gain=g, z_focus=focus_target_m,
                z_far=float(od[-1]),
            )
        _emit(
            on_progress,
            f"  diopter: anchor_m={anchor_m:.4f} gain={g:.3f} "
            f"cap={1/focus_target_m - 1/float(od[-1]):.4f}{_gain_note}",
        )
        if _side == "signed":
            _emit_front_lookup(
                on_progress, z_t=depth_m_arr, front=front_mask,
                beyond=_front_beyond_slab(
                    depth_m_arr, front_mask,
                    tensor["object_distances_m"][0],
                    _front_block_t["object_distances_m"],
                ),
                focus_m=focus_target_m,
                nodes=_front_nodes_dp,
            )
        name_suffix += f"_dio{g:.2f}"

    # S1 tone fix G: --tonemap input-lut. LUT fit + threshold resolution happen
    # only under input-lut (the default ``ci`` path does no second load).
    lut_xs = lut_ys = lut_sat = None
    if modes.tonemap == "input-lut":
        from summicron.io.tone_lut import auto_bright_threshold, fit_input_tone
        if _sdr_fut is not None:
            sdr_base = _sdr_fut.result()
        else:
            sdr_base = _load_sdr_base_linear(image_path, opts.downres)
        _sdr_fut = None
        if float(image_srgb.max()) <= 1.001:
            _emit(on_progress, "  tonemap input-lut: no HDR headroom; LUT ~ identity")
        lut_xs, lut_ys, _kx, _kk = fit_input_tone(image_srgb, sdr_base)
        lut_sat = (_kx, _kk)
        del sdr_base
        _auto_thr, _h09 = auto_bright_threshold(lut_xs, lut_ys)
        if opts.bright_pass_thresh is None or opts.bright_pass_thresh == "auto":
            bright_thr = _auto_thr
            _emit(
                on_progress,
                f"  bright-pass thr: {bright_thr:g} (auto, H(0.9)={_h09:g})",
            )
        else:
            bright_thr = float(opts.bright_pass_thresh)
        name_suffix += "_tlut"
    else:
        bright_thr = (
            1.0 if opts.bright_pass_thresh in (None, "auto")
            else float(opts.bright_pass_thresh)
        )
    if _sdr_ex is not None:
        _sdr_ex.shutdown(wait=False)  # prefetch used (done) or dropped (unused)
        _sdr_fut = _sdr_ex = None
    if opts.tensor_path is not None:
        name_suffix += f"_t-{tensor_name}-{tensor_sha[:8]}"
    elif (opts.lens or _art.DEFAULT_LENS) != _art.DEFAULT_LENS:
        name_suffix += f"_lens{opts.lens}"
    if fam.bright_stamp == "peak":
        name_suffix += "_peak"
    elif fam.bright_stamp_gain != DEFAULT_BRIGHT_STAMP_GAIN:
        name_suffix += f"_l1g{fam.bright_stamp_gain:g}"
    if _eval_sink is not None:
        _eval_sink["bright_thresh"] = bright_thr

    _emit(
        on_progress,
        f"Rendering (depth_scale="
        f"{depth_scale if modes.depth_mapping == 'linear' else '1.0 (ignored, diopter)'}"
        f", "
        f"hdr_source={hdr_src})...",
    )
    render_stats: dict = {}
    render_out, output_linear = render(
        image_srgb,
        tensor,
        depth_m=depth_m_arr,
        hdr_source=hdr_src,
        bright_thresh=bright_thr,
        bright_pass_region_size=opts.bright_pass_region_size,
        bright_pass_floor=opts.bright_pass_floor,
        bright_pass_norm_pct=opts.bright_pass_norm_pct,
        occlusion_compositing=getattr(opts, "occlusion_compositing", "off"),
        slab_batch_size=getattr(opts, "slab_batch_size", None),
        on_progress=on_progress,
        cancel=cancel,
        stats=render_stats,
        bright_stamp_gain=fam.bright_stamp_gain,
        engine=opts.engine,
        # s35 A5: the fixed front switch (API only). front_mask is None on
        # every folded path (switch off, v1 tensor, or no front block), which
        # keeps the render byte-identical to today.
        front_focus=_ff,
        front_mask=front_mask,
        # s37 B1: the fixed back-blend switch (API only); passed ONLY when not
        # legacy, so a legacy call keeps today's exact argument list.
        **({"back_blend": getattr(opts, "back_blend", "legacy")}
           if getattr(opts, "back_blend", "legacy") != "legacy" else {}),
        **({"box_parity": getattr(opts, "box_parity", "legacy")}
           if getattr(opts, "box_parity", "legacy") != "legacy" else {}),
        # s40: the back-halo switch (API only); passed ONLY when not "off".
        **({"back_halo": getattr(opts, "back_halo", "off")}
           if getattr(opts, "back_halo", "off") != "off" else {}),
        # s42: the edge-layer switch (API only); diopter mapping only ("on"
        # under another mapping is refused above, "auto" only says why not).
        **({"edge_layers": opts.edge_layers}
           if getattr(opts, "edge_layers", "off") == "on"
           or (getattr(opts, "edge_layers", "off") == "auto"
               and getattr(opts, "back_halo", "off") == "auto")
           else {}),
        **({"wedge_blend": opts.wedge_blend}
           if getattr(opts, "wedge_blend", "legacy") != "legacy" else {}),
        **({"_linear_depth": True}
           if modes.depth_mapping != "diopter"
           and getattr(opts, "edge_layers", "off") == "auto"
           and getattr(opts, "back_halo", "off") == "auto"
           else {}),
    )

    # Q-a: focus-fidelity metrics on the pre-shadow-match linear output.
    # private: Q-a probe/slow-test hook (_eval_sink)
    _q_alpha = render_stats.pop("alpha", None)
    _q_dmap = render_stats.pop("dmap", None)
    _q_ref = render_stats.pop("img_lin", None)
    focus_fidelity = None
    if focus_xy is not None and _q_alpha is not None and _q_ref is not None:
        try:
            from summicron.render import _quality
            focus_fidelity = _quality.focus_fidelity(
                output_linear, _q_ref, _q_alpha, focus_xy
            )
        except Exception as exc:  # diagnostics must never fail a render
            warnings.warn(
                f"Q1 focus-fidelity computation failed ({exc!r}); "
                "focus_fidelity=None",
                RuntimeWarning,
                stacklevel=2,
            )
            focus_fidelity = None
    if _eval_sink is not None:
        _eval_sink["alpha"] = _q_alpha
        _eval_sink["dmap"] = _q_dmap
        _eval_sink["ref_lin"] = _q_ref
        _eval_sink["defocus_ratios"] = np.asarray(
            tensor["defocus_ratios"], dtype=np.float64
        )
        _eval_sink["knee_ratio"] = render_stats.get("knee_ratio")
        if modes.depth_mapping == "diopter":
            with np.errstate(divide="ignore", invalid="ignore"):
                _eval_sink["dp"] = (
                    1.0 / float(focus_target_m)
                    - 1.0 / np.asarray(depth_m_arr, dtype=np.float64)
                ).astype(np.float32)
    del _q_alpha, _q_dmap, _q_ref

    shadow_gains_rgb = None
    if opts.shadow_match_mode == "off":
        if hdr_src == "none":
            output_u8 = render_out
        else:
            if lut_xs is not None:
                from summicron.io.tone_lut import apply_input_lut
                output_u8 = apply_input_lut(output_linear, lut_xs, lut_ys, lut_sat)
            else:
                from summicron.io.hdr_tonemap_macos import tonemap_core_image
                output_u8 = tonemap_core_image(output_linear)
    else:
        if ldr_ref_linear is None:
            raise RuntimeError(
                "--shadow-match-mode on requires LDR reference; internal: "
                "ldr_ref_linear was not captured."
            )
        from summicron.io.hdr_tonemap_macos import tonemap_core_image
        preview_u8 = tonemap_core_image(output_linear)
        preview_linear = srgb_to_linear(
            preview_u8.astype(np.float32) / 255.0
        )
        gain_map, gains_rgb = _ldr_shadow_match_gain(
            preview_linear,
            ldr_ref_linear,
            shadow_band_hi=opts.shadow_band_hi,
            max_gain=opts.shadow_match_max_gain,
            strength=opts.shadow_match_strength,
        )
        lifted_linear = output_linear * gain_map
        _emit(
            on_progress,
            f"  K11 shadow-match: gains_rgb = ("
            f"{float(gains_rgb[0]):.3f}, "
            f"{float(gains_rgb[1]):.3f}, "
            f"{float(gains_rgb[2]):.3f})"
            f" (strength={opts.shadow_match_strength}; "
            f"band_hi={opts.shadow_band_hi})",
        )
        output_u8 = tonemap_core_image(lifted_linear)
        shadow_gains_rgb = (
            float(gains_rgb[0]),
            float(gains_rgb[1]),
            float(gains_rgb[2]),
        )

    output_path: Path | None = None
    if not getattr(opts, "save", True):
        pass  # API-only: skip every disk write
    elif opts.out_path is not None:
        out_path = Path(opts.out_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        from PIL import Image as _PILImage
        if out_path.suffix.lower() == ".png":
            _PILImage.fromarray(output_u8, mode="RGB").save(str(out_path), "PNG")
        else:
            _PILImage.fromarray(output_u8, mode="RGB").save(
                str(out_path), "JPEG", quality=95
            )
        _emit(on_progress, f"  Saved: {out_path}")
        output_path = out_path
    else:
        output_path = save_results(
            output_u8, image_path.stem, out_dir,
            depth_scale=save_depth_scale, downres=opts.downres,
            name_suffix=name_suffix,
        )

    _emit(on_progress, "Done.")

    mode = "hdr" if hdr_src != "none" else "ldr"
    # ``output_linear`` semantics:
    # - HDR path: always populated (render() returns linear float32).
    # - LDR path: ``render_out`` and ``output_linear`` are the uint8 sRGB
    #   array and the linear float32 buffer respectively. Surface the
    #   linear buffer only when the caller asked for it.
    out_lin = output_linear if (mode == "hdr" or opts.return_linear) else None
    diagnostics = RenderDiagnostics(
        center_ssim=(
            focus_fidelity["ssim_band"] if focus_fidelity is not None else None
        ),
        focus_fidelity=focus_fidelity,
        bright_pixels_pct=float(render_stats.get("bright_pixels_pct", 0.0)),
        alpha_mean=float(render_stats.get("alpha_mean", 0.0)),
        shadow_gains_rgb=shadow_gains_rgb,
        warnings=tuple(warnings_collected),
        resolved={
            "hdr_source": hdr_src,
            "depth_source": modes.depth_source,
            "depth_guided": modes.depth_guided,
            "depth_mapping": modes.depth_mapping,
            "tonemap": modes.tonemap,
            "bright_pass_thresh": f"{bright_thr:g}",
            "lens": (
                "custom" if opts.tensor_path is not None
                else (opts.lens or _art.DEFAULT_LENS)
            ),
            "bright_stamp": fam.bright_stamp,
            **(
                {"tensor_name": tensor_name, "tensor_sha256": tensor_sha,
                 "tensor_schema": tensor.get("schema_version", "1.0"),
                 **({"tensor_kernels_sha256": _ksha} if (_ksha := (
                     _sg["kernels_sha256"] if _sg else facts.get("kernels_sha256"))) else {})}
                if opts.tensor_path is not None else {}
            ),
            **(
                {"bright_stamp_gain": f"{fam.bright_stamp_gain:g}"}
                if fam.bright_stamp_gain is not None else {}
            ),
        },
    )
    return RenderResult(
        output_u8=output_u8,
        output_linear=out_lin,
        mode=mode,  # type: ignore[arg-type]
        elapsed_s=0.0,  # api.render_image() overwrites with real wall time
        diagnostics=diagnostics,
        output_path=output_path,
    )


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint shim. Parses ``argv``, validates, runs the pipeline.

    P1.audit Items 3 + 9: signature is now ``main(argv) -> int`` so
    ``sys.exit(main())`` propagates the exit code. Successful renders
    return 0; ``parser.error()`` exits 2 directly.

    The pipeline body lives in :func:`_run_render_pipeline` as a pure
    refactor (driven by :class:`~summicron.render.api.RenderOptions`).
    GUIs and tests should use :func:`summicron.render.api.render_image`
    directly rather than synthesizing argv.
    """
    from summicron.render.api import RenderOptions

    parser = build_parser()
    args = parser.parse_args(argv)
    _validate_args(args, parser)
    opts = RenderOptions.from_argparse(args)
    return run_cli_render(lambda: _run_render_pipeline(opts))


def run_cli_render(run) -> int:
    """Shared CLI error contract (``isummicron render`` and ``main``).

    Validates ``ISUMMICRON_MAX_BYTES`` *before* ``run`` loads any image, then
    maps expected failures to one ``render: <msg>`` stderr line + exit 2.
    ``KeyboardInterrupt`` and other exceptions propagate, as do
    ``NotImplementedError`` / ``RecursionError`` (programming errors), and
    everything when ``ISUMMICRON_DEBUG`` is set to a non-empty value other
    than ``0`` (full traceback).
    """
    try:
        _budget_bytes()
        run()
    except (NotImplementedError, RecursionError):
        raise
    except (ValueError, RuntimeError, FileNotFoundError, ImportError,
            TensorValidationError) as e:
        if os.environ.get("ISUMMICRON_DEBUG", "") not in ("", "0"):
            raise
        print(f"render: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
