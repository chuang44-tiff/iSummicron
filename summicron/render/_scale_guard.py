"""Size guard for coarse-pitch PSF tensors (s41, stdlib only).

A coarse tensor (``pitch_mult`` > 1, e.g. the 85 mm Petzval stored at twice the
pitch) holds kernels that are correct only while the renderer *shrinks* them
to the job pitch. The renderer never upscales a kernel: at
``pix_scale = long_edge / corpus_ref_long_edge >= ZOOM_BELOW`` it uses the
stored kernel unzoomed, and the blur would come out at half size with no
warning. So a coarse tensor is refused above ``max_long_edge``.

Tensors with ``pitch_mult`` <= 1 (every other shipped lens) are never refused
here; a generic upscale check is a separate, open question.
"""
from __future__ import annotations

import math

# The renderer's zoom switch: a kernel is resampled only while pix_scale < 0.95.
ZOOM_BELOW = 0.95


def _valid_ref(corpus_ref) -> bool:
    try:
        v = float(corpus_ref)
    except (TypeError, ValueError):
        return False
    return math.isfinite(v) and v > 0


def as_pitch_mult(value) -> int:
    """``pitch_mult`` as an int >= 1; None means 1 (a full-pitch tensor).

    Raises ValueError for a non-scalar, a bool, a non-finite or fractional value, or a value < 1.
    """
    if value is None:
        return 1
    if getattr(value, "ndim", 0) != 0:
        raise ValueError(f"pitch_mult must be a scalar integer >= 1; got {value!r}")
    v = value.item() if hasattr(value, "item") else value  # a numpy 0-d array or scalar
    if isinstance(v, bool) or not isinstance(v, (int, float)):
        raise ValueError(f"pitch_mult must be a scalar integer >= 1; got {value!r}")
    if not math.isfinite(v) or v != math.floor(v) or v < 1:
        raise ValueError(f"pitch_mult must be an integer >= 1; got {value!r}")
    return int(v)


def max_long_edge(corpus_ref, pitch_mult) -> int | None:
    """Largest integer long edge ``n`` with ``n / corpus_ref < ZOOM_BELOW``.

    None when the tensor is not coarse (``pitch_mult`` <= 1) or ``corpus_ref``
    is not a positive finite number. Strict float evaluation, the same
    expression the renderer uses: 2856 -> 2713, 2000 -> 1899.
    """
    if not _valid_ref(corpus_ref) or as_pitch_mult(pitch_mult) <= 1:
        return None
    c = float(corpus_ref)
    n = int(math.floor(ZOOM_BELOW * c)) + 2
    while n > 0 and n / c >= ZOOM_BELOW:
        n -= 1
    return n


def refusal(h, w, corpus_ref, pitch_mult) -> str | None:
    """The refusal message for an ``h`` x ``w`` render, or None when it is fine."""
    m = as_pitch_mult(pitch_mult)
    if m <= 1:
        return None
    if not _valid_ref(corpus_ref):
        return (f"lens tensor is a coarse build (pitch x{m}) with no valid "
                f"corpus_ref_long_edge; rebuild it with scripts/build_psf --pitch-mult")
    mx = max_long_edge(corpus_ref, m)
    long_edge = max(int(h), int(w))
    if long_edge <= mx:
        return None
    return (f"lens tensor is a coarse build (pitch x{m}), correct up to {mx} px "
            f"long edge; this render is {int(w)}x{int(h)}; use --downres "
            f"{min(2048, mx)} (or <= {mx}), or build a full-pitch tensor "
            f"(scripts/build_psf --pitch-mult 1) and pass it with --tensor "
            f"--engine reference")
