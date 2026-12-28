"""2-D real FFT on the Apple GPU with twiddle factors made in float64.

The FFT that ships with MLX computes its twiddle factors in fast float32 and
gets the higher ones by repeated multiplication, which adds visible error
around very bright lights. This module keeps one table per size, made in
float64 and stored in float32, and runs the transform in its own Metal kernels
(Stockham, radix 8/4/9/3/2).

:func:`rfft2` and :func:`irfft2` have the shapes and scaling of
``mlx.core.fft.rfft2`` / ``irfft2``. The kernels handle square transforms of
side N with N even, factors 2 and 3 only, and N <= :data:`N_MAX`; everything
else goes to ``mx.fft``.

Each line of a batch is transformed on its own, so a result does not depend on
the batch size. Call these on a GPU stream (the kernels have no CPU version).

``mlx`` is imported only inside functions: the package imports without it. No
MLX array is kept between calls, so clearing the MLX cache or changing its
limit needs no care here.
"""
from __future__ import annotations

import hashlib
import operator
import threading
from functools import lru_cache

import numpy as np

# Each thread group holds two float2 arrays of N entries, 16 * N bytes of
# threadgroup memory. Apple silicon GPUs allow 32 KB, so this cap uses half.
N_MAX = 1024

_KERNELS: dict = {}                 # (kind, n) -> compiled Metal kernel (no buffers)
_KERNELS_LOCK = threading.Lock()


def _radices(n: int):
    out = []
    for r in (8, 4, 9, 3, 2):
        while n % r == 0:
            out.append(r)
            n //= r
    return out if n == 1 else None


def supported(n: int) -> bool:
    """True when a side of ``n`` is transformed by this module's own kernels."""
    return 2 <= n <= N_MAX and n % 2 == 0 and _radices(n) is not None


_HEADER = """
static inline float2 cm(float2 a, float2 b) { return float2(a.x*b.x - a.y*b.y, a.x*b.y + a.y*b.x); }
static inline float2 mi(float2 a) { return float2(a.y, -a.x); }          // a * -i
static inline void d2(thread float2* x) { float2 t = x[0]; x[0] = t + x[1]; x[1] = t - x[1]; }
static inline void d3(thread float2* x) {
  float2 s = x[1] + x[2], d = mi(x[1] - x[2]) * 0.8660254037844386f, m = x[0] - 0.5f * s;
  x[0] = x[0] + s; x[1] = m + d; x[2] = m - d; }
static inline void d4(thread float2* x) {
  float2 a = x[0] + x[2], b = x[0] - x[2], c = x[1] + x[3], d = mi(x[1] - x[3]);
  x[0] = a + c; x[1] = b + d; x[2] = a - c; x[3] = b - d; }
static inline void d8(thread float2* x) {
  float2 e[4] = {x[0], x[2], x[4], x[6]}, o[4] = {x[1], x[3], x[5], x[7]};
  d4(e); d4(o);
  const float h = 0.7071067811865476f;
  o[1] = float2(o[1].x + o[1].y, o[1].y - o[1].x) * h; o[2] = mi(o[2]);
  o[3] = float2(o[3].y - o[3].x, -o[3].x - o[3].y) * h;
  for (int i = 0; i < 4; i++) { x[i] = e[i] + o[i]; x[i+4] = e[i] - o[i]; } }
static inline void d9(thread float2* x) {
  float2 a[3] = {x[0], x[3], x[6]}, b[3] = {x[1], x[4], x[7]}, c[3] = {x[2], x[5], x[8]};
  d3(a); d3(b); d3(c);
  b[1] = cm(b[1], float2(0.7660444431189780f, -0.6427876096865393f));
  b[2] = cm(b[2], float2(0.1736481776669303f, -0.9848077530122081f));
  c[1] = cm(c[1], float2(0.1736481776669303f, -0.9848077530122081f));
  c[2] = cm(c[2], float2(-0.9396926207859084f, -0.3420201433256687f));
  for (int i = 0; i < 3; i++) { float2 t[3] = {a[i], b[i], c[i]}; d3(t); x[i] = t[0]; x[i+3] = t[1]; x[i+6] = t[2]; } }
"""


def _core(n: int):
    """Metal code for the forward DFT of the threadgroup array ``A`` (with ``B``
    as the second buffer). Returns ``(code, name of the result array)``."""
    code, a, b, p = [], "A", "B", 1
    for r in _radices(n):
        m = n // r
        tw = "" if p == 1 else (
            f"for (int t = 1; t < {r}; t++) {{ int q = t * k * {n // (p * r)}; "
            f"x[t] = cm(x[t], float2(tw[2*q], tw[2*q+1])); }}")
        code.append(f"""
  threadgroup_barrier(mem_flags::mem_threadgroup);
  for (int i = tid; i < {m}; i += TG) {{
    float2 x[{r}]; int k = i % {p}; int j = (i - k) * {r} + k;
    for (int t = 0; t < {r}; t++) x[t] = {a}[i + t * {m}];
    {tw}
    d{r}(x);
    for (int t = 0; t < {r}; t++) {b}[j + t * {p}] = x[t];
  }}""")
        a, b, p = b, a, p * r
    code.append("\n  threadgroup_barrier(mem_flags::mem_threadgroup);")
    return "".join(code), a


def _threads(n: int) -> int:
    """Threads per thread group (one thread group transforms one line)."""
    return {324: 36, 512: 64}.get(n, max(4, n // 8))


def _source(kind: str, n: int) -> str:
    core, res = _core(n)
    nc = n // 2 + 1
    head = (f"const int TG = {_threads(n)}; int tid = thread_position_in_threadgroup.x; "
            f"long line = threadgroup_position_in_grid.x, im = threadgroup_position_in_grid.y;\n"
            f"threadgroup float2 A[{n}]; threadgroup float2 B[{n}];\n")
    if kind == "rf":    # pairs of real rows -> half spectra, unscaled; rows >= nz are zero
        return f"""{head}
  long r0 = im * {n * n} + 2 * line * {n}, o0 = im * {n * nc} + 2 * line * {nc};
  bool live = 2 * line < nz[0];
  if (live) {{
  bool two = 2 * line + 1 < nz[0];
  for (int i = tid; i < {n}; i += TG) A[i] = float2(inp[r0 + i], two ? inp[r0 + {n} + i] : 0.0f);
  {core}
  }}
  for (int k = tid; k < {nc}; k += TG) {{
    if (!live) {{ out[o0 + k] = complex64_t(0, 0); out[o0 + {nc} + k] = complex64_t(0, 0); continue; }}
    float2 z = {res}[k], w = {res}[k ? {n} - k : 0];
    out[o0 + k] = complex64_t(0.5f * (z.x + w.x), 0.5f * (z.y - w.y));
    out[o0 + {nc} + k] = complex64_t(0.5f * (z.y + w.y), 0.5f * (w.x - z.x));
  }}"""
    if kind in ("cf", "ci"):    # one column of the half spectrum, forward or inverse
        s = "" if kind == "cf" else "-"
        return f"""{head}
  long c0 = im * {n * nc} + line;
  for (int i = tid; i < {n}; i += TG) {{ auto v = inp[c0 + (long)i * {nc}]; A[i] = float2(v.real, {s}v.imag); }}
  {core}
  for (int i = tid; i < {n}; i += TG) {{ float2 v = {res}[i]; out[c0 + (long)i * {nc}] = complex64_t(v.x, {s}v.y); }}"""
    # "ri": pairs of half spectra -> real rows from rows[0] on, scaled by 1 / n^2
    return f"""{head}
  long y = rows[0] + 2 * line, i0 = im * {n * nc} + y * {nc}, o0 = im * {n * n} + y * {n};
  bool two = y + 1 < {n};
  for (int k = tid; k < {n}; k += TG) {{
    bool c = k > {n // 2}; int q = c ? {n} - k : k;
    auto a = inp[i0 + q]; auto b = inp[i0 + (two ? {nc} : 0) + q];
    float2 u = float2(a.real, c ? -a.imag : a.imag), v = float2(b.real, c ? -b.imag : b.imag);
    if (q == 0 || q == {n // 2}) {{ u.y = 0; v.y = 0; }}
    float2 z = float2(u.x - v.y, u.y + v.x);
    A[k] = float2(z.x, -z.y);
  }}
  {core}
  const float sc = {1.0 / (n * n):.17g}f;
  for (int i = tid; i < {n}; i += TG) {{
    float2 v = {res}[i]; out[o0 + i] = v.x * sc; if (two) out[o0 + {n} + i] = -v.y * sc; }}"""


def _kernel(kind: str, n: int):
    import mlx.core as mx

    with _KERNELS_LOCK:
        k = _KERNELS.get((kind, n))
        if k is None:
            source = _source(kind, n)
            # the digest keeps two different sources from ever sharing a name
            digest = hashlib.sha1((_HEADER + source).encode()).hexdigest()[:10]
            extra = {"rf": ["nz"], "ri": ["rows"]}.get(kind, [])
            k = _KERNELS[(kind, n)] = mx.fast.metal_kernel(
                name=f"summicron_fft_{kind}_{n}_{digest}",
                input_names=["inp", "tw", *extra], output_names=["out"],
                source=source, header=_HEADER)
    return k


@lru_cache(maxsize=None)
def _twiddles(n: int) -> np.ndarray:
    """exp(-2 pi i k / n), k < n, as interleaved float32 pairs from float64."""
    a = 2 * np.pi * np.arange(n) / n
    tw = np.stack([np.cos(a), -np.sin(a)], 1).astype(np.float32).reshape(-1)
    tw.setflags(write=False)
    return tw


def _run(kind, n, inp, lines, batch, shape, dtype, extra=()):
    """``lines`` thread groups per transform, ``batch`` transforms."""
    import mlx.core as mx

    tg = _threads(n)
    return _kernel(kind, n)(
        inputs=[inp, mx.array(_twiddles(n)), *extra], grid=(tg * lines, batch, 1),
        threadgroup=(tg, 1, 1), output_shapes=[shape], output_dtypes=[dtype])[0]


def rfft2(a, nz=None):
    """``mx.fft.rfft2(a)`` over the last two axes.

    ``nz``: the caller states that every row at index ``nz`` or beyond is zero
    (0 <= nz <= number of rows); those rows are not read and count as zero.
    """
    import mlx.core as mx

    rows = a.shape[-2]
    if nz is not None:
        nz = operator.index(nz)
        if not 0 <= nz <= rows:
            raise ValueError(f"nz={nz} outside 0..{rows}")
    n = a.shape[-1]
    if rows != n or not supported(n) or a.size == 0 or a.dtype != mx.float32:
        return mx.fft.rfft2(a)
    batch, nc = a.size // (n * n), n // 2 + 1
    shape = (*a.shape[:-1], nc)
    half = _run("rf", n, a, n // 2, batch, shape, mx.complex64,
                [mx.array([n if nz is None else nz], mx.int32)])
    return _run("cf", n, half, nc, batch, shape, mx.complex64)


def irfft2(X, s, rows=None):
    """``mx.fft.irfft2(X, s=s)`` over the last two axes.

    ``rows = (first, count)``: only these output rows are needed. The content of
    all other rows is UNDEFINED (they may hold anything), so the caller must not
    read them.
    """
    import mlx.core as mx

    h, n = (int(v) for v in s)
    first, count = (0, h) if rows is None else (operator.index(v) for v in rows)
    if not (0 <= first and 1 <= count and first + count <= h):
        raise ValueError(f"rows={rows} outside the {h} output rows")
    nc = n // 2 + 1
    if (h != n or not supported(n) or X.ndim < 2 or tuple(X.shape[-2:]) != (n, nc)
            or X.size == 0 or X.dtype != mx.complex64):
        return mx.fft.irfft2(X, s=(h, n))
    batch = X.size // (n * nc)
    cols = _run("ci", n, X, nc, batch, X.shape, mx.complex64)
    # rows are transformed in pairs (2k, 2k + 1), so start on an even row: the
    # requested rows then have the same bytes as in the full inverse
    start = first - first % 2
    return _run("ri", n, cols, (first + count - start + 1) // 2, batch, (*X.shape[:-1], n),
                mx.float32, [mx.array([start], mx.int32)])
