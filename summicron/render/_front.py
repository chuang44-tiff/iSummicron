"""Front-of-focus slab weights and compositing (leaf module; numpy only, no I/O).

The front partition runs on the front coordinate ``c = -z`` (object metres,
negated) over ``[focus, f1 .. fF]``: nearer objects have a larger ``c``, so the
grid is ascending exactly as ``convolve.compute_slab_weights`` expects.  The
smoothstep shape is the same, but there is NO hidden endpoint clamp: pixels
nearer than the last front node are returned in ``beyond`` and carry zero
weight; the caller routes them explicitly.  The back and front nodes are never
joined into one grid: that would move weight off the focus delta and could put
a back pixel on a front node.

The module also holds :func:`front_composite`, which lays the blurred
foreground over the back-focus render (here ``m`` is the front-pixel mask and
``b = 1 - m``). Source weights with a snap to focus feed ONE additive front
group, scattered through ``convolve._scatter_one_slab_fixed_d_basis`` (radial
bins x angle wedges) with an L1 coverage over the closed-form weight_sum, and
the composite is ``(C_F + t*b*B') / max(A_F + t*b, eps)`` on the support S.

It also fills in what lies behind a foreground silhouette (the "V2c" inpaint,
as the names in the code call it). The behind sources are masked by the
CONTINUOUS mask ``u = 1 - m*(1 - a_f)`` (exactly 1.0 off the front mask,
``a_f`` on it, so a front light over a near-focus front surface is blurred
continuously across focus; the step that keeps foreground colour out of the
back blur, "V2b", uses the same form). They are scattered through the FRONT
kernel at each row's node, weighted at the OUTPUT pixel by the front partition
``w_f[j]`` restricted to m; the normalised accumulators give
``B_i = col_i / max(cov_i, _V2B_COV_FLOOR)`` and the continuous ramp
``r = _inpaint_ramp(cov_i)``, and the composite becomes
``(C_F + t*(b*B' + m*r*cov_i*B_i)) / max(A_F + t*bc, eps)`` with
``bc = b + m*r*cov_i``. The module flag ``_V2C_ENABLED`` = False skips the
inpaint and gives exactly the composite without it (used by tests).

The composite is split into ONE shared plan (:func:`_front_plan`, every
non-convolution item built once per render), a pluggable per-row executor
(``executor=None`` means the module-level :func:`reference_executor`, four
``_scatter_one_slab_fixed_d_basis`` calls per active row through the
``convolve`` module attribute, with the per-row masked buffers built by shared
code in :func:`_front_row_buffers`) and ONE shared tail (:func:`_front_tail`,
the composite arithmetic). Keep the float operations and their order: the
reference render must stay byte-identical.
It imports ``convolve`` lazily inside the function only, so importing this
module stays a numpy-only leaf (no render import cycle).
"""
from __future__ import annotations

import sys

import numpy as np

_ROUND_TOL = 1e-6  # relative slack for float32 rounding at the focus node

# Composite constants.
_FRONT_EPS = 1e-3      # composite denominator floor
_V2B_COV_FLOOR = 1e-3  # floor on the coverage of the image behind the front
# Inpaint gate: r = clip((cov_i - _INPAINT_RAMP_LO) / _INPAINT_RAMP_WIDTH,
# 0, 1). It is a continuous ramp, not a hard step on cov_i.
_INPAINT_RAMP_LO = 0.01     # ramp lower edge
_INPAINT_RAMP_WIDTH = 0.02  # ramp width
# False skips the inpaint gathers entirely and reproduces, byte for byte, the
# composite without the inpaint. The tests monkeypatch it to False to prove
# that they notice when the inpaint is missing.
_V2C_ENABLED = True


# --- Memory use of the front phase at native resolution: lazy arrays --------
# The composite builds many full-frame float32 arrays that NO production
# reader ever touches after a first use: ``img_bright``/``img_diffuse`` are
# only consumed inside the per-row colour buffers (the product is rebuilt
# from the cached split weight with the SAME elementwise ops, so the bytes
# are identical), and the five V2c inpaint padded buffers are consumed once
# by the hoisted image spectra of ``reference_executor`` (and read directly
# by the float64 stress-truth fixture). A dict whose values materialise on
# first read keeps every key PRESENT (``in``/``keys()``/``len`` unchanged,
# so every executor still receives the same plan object) while the peak RSS
# only counts what a moment actually touches.
# ``cache=True`` (the shared plan): the first read caches into the dict, so
# every reader receives the identical array object. ``cache=False`` (the
# per-row buffers of :func:`_front_row_buffers`): every read recomputes the
# byte-identical array and the CALLER owns its lifetime. The masked buffers
# then exist only while a scatter call holds the local reference: this is
# per-row streaming (build row j's masked buffers, run its calls, free them)
# taken down to single buffers.
_LAZY_MISSING = object()  # placeholder stored under an un-materialised key


# --- Memory use of the front phase: returning freed pages -------------------
# macOS keeps freed large blocks as MADV_FREE_REUSABLE pages that still count
# in the resident set until the zone is asked to give them back, so the
# ``maximum resident set size`` of a render that frees and re-allocates tens
# of full-frame planes sits several GiB above its live data (measured at
# native: 5.65 GiB resident at ``render()`` entry with 0.65 GiB of live
# arrays; 1.77 GiB after the call below). ``malloc_zone_pressure_relief`` is
# the documented libmalloc call that returns those free pages; it changes no
# value, only the address-space bookkeeping. Best effort: a no-op off macOS
# or when the symbol is missing, never an error.
_RELIEF_FN = None  # None = not looked up yet, False = unavailable


def _release_freed_memory():
    """Return freed-but-resident malloc pages to the OS (macOS only)."""
    global _RELIEF_FN
    if _RELIEF_FN is None:
        _RELIEF_FN = False
        if sys.platform == "darwin":
            try:
                import ctypes

                fn = ctypes.CDLL(None).malloc_zone_pressure_relief
                fn.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
                fn.restype = ctypes.c_size_t
                _RELIEF_FN = fn
            except Exception:  # pragma: no cover - platform dependent
                _RELIEF_FN = False
    if _RELIEF_FN:
        try:
            _RELIEF_FN(None, 0)
        except Exception:  # pragma: no cover - never fail a render
            pass


class _LazyDict(dict):
    """Dict with on-read materialised large arrays (see above)."""

    def __init__(self, items=(), lazy=None, *, cache=True):
        super().__init__(items)
        self._lazy = dict(lazy or {})
        self._cache = bool(cache)
        for key in self._lazy:
            dict.__setitem__(self, key, _LAZY_MISSING)

    def __getitem__(self, key):
        val = dict.__getitem__(self, key)
        if val is not _LAZY_MISSING:
            return val
        val = self._lazy[key]()
        if self._cache:
            dict.__setitem__(self, key, val)
        return val

    def get(self, key, default=None):
        try:
            return self[key]
        except KeyError:
            return default

    def items(self):
        return [(k, self[k]) for k in dict.keys(self)]

    def values(self):
        return [self[k] for k in dict.keys(self)]

    def set_lazy(self, key, factory):
        """Add a lazy key AFTER construction (the key is present at once;
        the value materialises on first read)."""
        self._lazy[key] = factory
        dict.__setitem__(self, key, _LAZY_MISSING)


def _v2c_colour_arrays(plan):
    """The (full, diffuse, bright) inpaint buffers masked by ``u``, built on
    demand. Reflect-pad of ``u = plan["u"]`` times the cached front split and
    its diffuse term ``img_padded - img_padded*bright_mask`` (the same
    expressions as ``img_bright``/``img_diffuse``).
    The caller owns the returned tuple, so the buffers live only while the
    image spectra are built (reference) or for one row (tiled/gpu) instead of
    the whole phase."""
    ip = plan["img_padded"]
    bm = plan["bright_mask"]
    pf = plan["front_pad"]
    up3 = np.pad(plan["u"], ((pf, pf), (pf, pf)), mode="reflect")[:, :, None]
    ib = ip * bm
    # float32 products formed in place (``(ip - ib) * up3`` and ``ib * up3``
    # reuse their own temporaries), to save memory.
    full = ip * up3
    diff = ip - ib
    diff *= up3
    ib *= up3
    return (full.astype(np.float32, copy=False), diff, ib)


def _v2c_cov_arrays(plan):
    """The (u3, bright-zero) inpaint coverage buffers, built on demand."""
    pf = plan["front_pad"]
    Hp, Wp = plan["Hp"], plan["Wp"]
    u_pad = np.pad(plan["u"], ((pf, pf), (pf, pf)), mode="reflect")
    u3 = np.empty((Hp, Wp, 3), dtype=np.float32)
    u3[..., 0] = u_pad
    u3[..., 1] = u_pad
    u3[..., 2] = u_pad
    return u3, np.zeros((Hp, Wp, 3), dtype=np.float32)


def _front_grid(z_t, front, od_front_with_focus):
    """The shared validation + clamp prefix of :func:`front_slab_weights`:
    returns ``(c, grid, beyond, active)``. Split out so that the first call in
    ``render()``, which only needs ``beyond``, never builds the (F+1, H, W)
    weight stack."""
    z_t = np.asarray(z_t, dtype=np.float32)
    front = np.asarray(front, dtype=bool)
    if front.shape != z_t.shape:
        raise ValueError(f"front shape {front.shape} != z_t shape {z_t.shape}")
    od = np.asarray(od_front_with_focus, dtype=np.float32)
    if od.ndim != 1 or od.size < 2:
        raise ValueError("od_front_with_focus must be 1-D with focus + >= 1 front node")
    grid = -od  # ascending c
    if not np.all(np.diff(grid) > 0):
        raise ValueError("front object distances must be strictly decreasing")
    c = -z_t
    # float32 rounding at the focus node only: front pixel a hair "behind" it.
    low = front & (c < grid[0])
    if low.any():
        if np.any(grid[0] - c[low] > _ROUND_TOL * abs(float(grid[0]))):
            raise ValueError("front pixel farther than the focus node (z_t > focus)")
        c = np.where(low, grid[0], c).astype(np.float32)
    beyond = front & (c > grid[-1])
    active = front & ~beyond
    return c, grid, beyond, active


def front_beyond(z_t, front, od_front_with_focus):
    """The ``beyond`` mask of :func:`front_slab_weights` alone: the boolean
    ``front & (c > c_last)`` with the same validation, without the
    (F+1, H, W) weight stack (13 planes at native)."""
    return _front_grid(z_t, front, od_front_with_focus)[2]


def _raw_weight_row(c, grid, d, active):
    """Node ``d``'s un-normalised partition plane of :func:`front_slab_weights`
    Shared by the stack builder and by :class:`FrontPartition`, which keeps
    only one row resident; both must use these float32 expressions in this
    order so their bytes agree."""
    G = grid.shape[0]
    H, W = c.shape
    left_foot = grid[d - 1] if d > 0 else grid[0]
    left_peak = grid[d]
    right_peak = grid[d + 1] if d + 1 < G else grid[-1]
    right_foot = grid[d + 2] if d + 2 < G else grid[-1]
    ws = np.zeros((H, W), dtype=np.float32)
    if left_peak > left_foot:
        m = (c >= left_foot) & (c < left_peak)
        t = np.clip((c - left_foot) / (left_peak - left_foot), 0.0, 1.0).astype(np.float32)
        ws = np.where(m, t * t * (3.0 - 2.0 * t), ws)
    ws = np.where((c >= left_peak) & (c <= right_peak), np.float32(1.0), ws)
    if right_foot > right_peak:
        m = (c > right_peak) & (c <= right_foot)
        t = np.clip((c - right_peak) / (right_foot - right_peak), 0.0, 1.0).astype(np.float32)
        ws = np.where(m, (1.0 - t) * (1.0 - t) * (3.0 - 2.0 * (1.0 - t)), ws)
    # float32, the dtype the stack stores (the original ``w[d] = ...`` cast).
    return np.where(active, ws, np.float32(0.0)).astype(np.float32, copy=False)


class FrontPartition:
    """The front partition of unity of :func:`front_slab_weights` with ONE
    row resident, to save memory: the (F+1, H, W) stack is 13 planes,
    ~1.2 GiB at native.

    Built from the same inputs; ``part[j]`` returns row ``j`` with exactly the
    bytes of ``front_slab_weights(...)[0][j]`` (same raw row expressions via
    :func:`_raw_weight_row`, the same in-order float32 sum ``wsum`` formed once
    at construction, the same ``np.maximum(wsum, 1e-12)`` and the same
    ``np.where(active, raw / wsum, 0)``), recomputed when the row is not the
    cached one. It holds ``c`` (1 plane), ``wsum`` (1 plane), ``active`` (bool)
    and the last row read. ``np.asarray(part)`` builds the full stack. Read-only
    rows: callers must not write into a returned row.
    """

    dtype = np.dtype(np.float32)
    ndim = 3

    def __init__(self, z_t, front, od_front_with_focus):
        c, grid, _beyond, active = _front_grid(z_t, front, od_front_with_focus)
        self._c, self._grid, self._active = c, grid, active
        G = grid.shape[0]
        wsum = None
        for d in range(G):
            raw = _raw_weight_row(c, grid, d, active)
            if wsum is None:
                wsum = raw
            else:
                wsum += raw
            del raw
        self._wsum = np.maximum(wsum, 1e-12)
        del wsum
        self.shape = (G,) + tuple(c.shape)
        self._cache_j = -1
        self._cache = None

    def __len__(self):
        return self.shape[0]

    def row(self, j):
        j = int(j)
        if not 0 <= j < self.shape[0]:
            raise IndexError(f"row {j} out of range for {self.shape[0]} rows")
        if j != self._cache_j:
            self._cache = None
            self._cache = np.where(
                self._active,
                _raw_weight_row(self._c, self._grid, j, self._active) / self._wsum,
                np.float32(0.0)).astype(np.float32, copy=False)
            self._cache_j = j
        return self._cache

    def __getitem__(self, j):
        if isinstance(j, (int, np.integer)):
            return self.row(j)
        return np.asarray(self)[j]

    def __array__(self, dtype=None, copy=None):
        w = np.empty(self.shape, dtype=np.float32)
        for j in range(self.shape[0]):
            w[j] = self.row(j)
        return w if dtype is None else w.astype(dtype, copy=False)


class TentFrontPartition(FrontPartition):
    """The front partition as linear hats in DIOPTERS in front of the focus,
    ONE row resident.

    Subclasses :class:`FrontPartition` so :func:`_weights_f32` keeps it lazy.
    Same inputs and the same ``_front_grid`` validation / ``active`` mask.
    Node coordinates ``n_f[j] = 1/od_f[j] - 1/od_f[0]``; pixel coordinate
    ``x_f = clip(1/max(-c, 1e-6) - 1/od_f[0], 0, n_f[-1])``, float64 (held,
    8 B/px, as the parent holds ``c`` + ``wsum`` in float32); row j is the
    hat on (x_f, n_f), zero where not ``active``, cast to float32 last. The
    rows sum to 1 on active pixels with no normalisation.
    """

    def __init__(self, z_t, front, od_front_with_focus):
        c, grid, _beyond, active = _front_grid(z_t, front, od_front_with_focus)
        od = -grid.astype(np.float64)
        self._n = 1.0 / od - 1.0 / od[0]
        x = c.astype(np.float64)
        with np.errstate(divide="ignore", invalid="ignore"):
            np.negative(x, out=x)
            np.maximum(x, 1e-6, out=x)
            np.reciprocal(x, out=x)
            x -= 1.0 / od[0]
            np.clip(x, 0.0, self._n[-1], out=x)
        self._x = x
        del x
        self._off = ~(active & np.isfinite(self._x))  # 1 B/px, inactive or NaN
        self.shape = (od.shape[0],) + tuple(c.shape)
        self._cache_j = -1
        self._cache = None

    def row(self, j):
        j = int(j)
        G = self.shape[0]
        if not 0 <= j < G:
            raise IndexError(f"row {j} out of range for {G} rows")
        if j != self._cache_j:
            self._cache = None
            n, x = self._n, self._x
            with np.errstate(invalid="ignore"):
                w = None
                if j > 0:
                    w = x - n[j - 1]
                    w /= n[j] - n[j - 1]
                if j < G - 1:
                    fall = n[j + 1] - x
                    fall /= n[j + 1] - n[j]
                    if w is None:
                        w = fall
                    else:
                        np.minimum(w, fall, out=w)
                        del fall
                np.clip(w, 0.0, 1.0, out=w)
            w[self._off] = 0.0
            self._cache = w.astype(np.float32)
            del w
            self._cache_j = j
        return self._cache


def _weights_f32(w_f):
    """``w_f`` as the plan/omega code reads it: a :class:`FrontPartition`
    stays lazy, anything else is the usual float32 array."""
    return w_f if isinstance(w_f, FrontPartition) else np.asarray(w_f, dtype=np.float32)


def front_slab_weights(z_t, front, od_front_with_focus):
    """Return ``(w, beyond)``.

    ``z_t`` (H, W) equivalent object distances; ``front`` (H, W) bool;
    ``od_front_with_focus`` (F+1,) object distances ``[z_focus, z_f1 .. z_fF]``
    (strictly decreasing).  ``w`` is ``(F+1, H, W)`` float32: row 0 is the
    focus row, row j the j-th front node.  Non-front and beyond pixels have
    all-zero weight; non-beyond front pixels sum to 1.  ``beyond`` is the
    boolean mask ``front & (c > c_last)``.
    """
    c, grid, beyond, active = _front_grid(z_t, front, od_front_with_focus)
    G = grid.shape[0]
    H, W = c.shape

    w = np.zeros((G, H, W), dtype=np.float32)
    for d in range(G):
        w[d] = _raw_weight_row(c, grid, d, active)

    # The normalisation runs per node IN PLACE. The loop below does the same
    # float32 adds, in node order (((w0 + w1) + w2) ...), as
    # ``w.sum(axis=0)``, and the divide and ``np.where(active, ., 0)`` are
    # elementwise, so the bytes are identical while the stack-sized
    # temporaries (~4 x 13 planes) never exist.
    wsum = w[0].copy()
    for d in range(1, G):
        wsum += w[d]
    wsum = np.maximum(wsum, 1e-12)
    for d in range(G):
        w[d] = np.where(active, w[d] / wsum, np.float32(0.0))
    return w, beyond


def front_source_weights(front_mask, a_f, w_f):
    """Source-side snap weights.

    ``omega_0 = m*(a_f + (1 - a_f)*w_f0)`` and
    ``omega_j = m*(1 - a_f)*w_fj`` for ``j = 1..F``, so ``Σ_j omega_j = m``
    (rows of ``w_f`` are the front partition, with pixels past the nearest
    node clamped to it: a partition of unity on every front pixel).
    ``front_mask`` is the bool ``(H, W)`` mask of front pixels, decided by the
    sign of the float64 diopter offset (never by comparing float32
    distances); ``a_f`` the identity-snap alpha from the front defocus map;
    ``w_f`` the ``(F+1, H, W)`` front partition from :func:`front_slab_weights`.
    """
    m = np.asarray(front_mask, dtype=np.float32)
    a = np.clip(np.asarray(a_f, dtype=np.float32), 0.0, 1.0)
    w = np.asarray(w_f, dtype=np.float32)
    if w.ndim != 3:
        raise ValueError(f"w_f must be (F+1, H, W); got {w.shape}")
    F1 = w.shape[0]
    omega = np.zeros((F1,) + m.shape, dtype=np.float32)
    omega[0] = m * (a + (1.0 - a) * w[0])
    one_minus = m * (1.0 - a)
    for j in range(1, F1):
        omega[j] = one_minus * w[j]
    return omega


def front_source_weight_row(front_mask, a_f, w_f, j):
    """``omega[j]`` of :func:`front_source_weights` alone: the same
    float32 expressions as that function's row ``j`` (``omega_0 = m*(a +
    (1 - a)*w_0)``, ``omega_j = m*(1 - a)*w_j``), so every byte equals the
    full stack's row without the (F+1, H, W) array being resident."""
    m = np.asarray(front_mask, dtype=np.float32)
    a = np.clip(np.asarray(a_f, dtype=np.float32), 0.0, 1.0)
    w = _weights_f32(w_f)
    if j == 0:
        return (m * (a + (1.0 - a) * w[0])).astype(np.float32)
    one_minus = m * (1.0 - a)
    return (one_minus * w[j]).astype(np.float32)


def _inpaint_ramp(cov_i):
    """The continuous inpaint gate: ``r = clip((cov_i - _INPAINT_RAMP_LO) /
    _INPAINT_RAMP_WIDTH, 0, 1)``, used in place of a hard step on ``cov_i``.
    Continuous, so a round-off difference between engines cannot flip a
    pixel's behind weight by a whole step. float32, same shape as ``cov_i``.
    """
    return np.clip(
        (np.asarray(cov_i, dtype=np.float32) - np.float32(_INPAINT_RAMP_LO))
        / np.float32(_INPAINT_RAMP_WIDTH),
        np.float32(0.0), np.float32(1.0),
    ).astype(np.float32)


def _front_plan(
    *, front_mask, img_lin, back_out, a_f, w_f, front_block,
    S_b, S,
    radial_frac_map, r_centers, wedge_idx, pix_scale, H, W,
    bright_thresh, bright_pass_region_size, bright_pass_floor,
    bright_pass_norm_pct, bright_stamp_gain, v2c,
    box_parity="legacy",
):
    """The shared front plan: every piece of non-convolution state of one
    composite, built ONCE per render by shared CPU code and received BY
    IDENTITY by the executor of every active row.

    Holds ``omega`` (source weights), the active-row list (a row is skipped
    when the full-frame ``float(omega[j].max()) < conv._EMPTY_SKIP_THRESH``;
    activity is decided on omega, never on the inpaint weight
    ``m * w_f[j]``, so a row with little omega gets no inpaint either; this is
    a known quirk that every engine must reproduce), the front partition
    ``w_f`` / alpha ``a_f`` inputs, the behind mask ``u`` and its inpaint
    buffers, ``S`` / ``S_b``, the front bright split (recomputed on the
    front-padded image), ``kf_all`` (row 0 = ``_make_delta(Hf)``, rows 1..F =
    ``kernels_front`` in file order, never a mirrored/flipped back kernel) and
    the geometry. The per-row omega-masked buffers are NOT here: they are
    streamed per row by :func:`_front_row_buffers` (build row j's buffers, run
    its calls, free them) together with that row's inpaint read region
    ``"region_v2c"`` (the colour/coverage read region ``"region_cc"`` is ``S``
    itself). The full-frame hoisted spectra (``_build_image_fft_state``)
    are NOT here either: the tiled and gpu engines never hoist; the reference
    executor builds and caches them in the plan.
    """
    from summicron.render import convolve as conv

    kernels_front = np.asarray(front_block["kernels"], dtype=np.float32)
    if kernels_front.ndim != 4:
        raise ValueError(
            f"front kernel block must be 4D (R, F, Hf, Hf); got {kernels_front.shape}"
        )
    R, F, Hf, Wf = (int(x) for x in kernels_front.shape)
    if Hf != Wf or Hf % 2 == 0:
        raise ValueError(f"front kernels must be square and odd-sided; got ({Hf}, {Wf})")
    # To save memory, omega is decided ROW BY ROW through
    # :func:`front_source_weight_row` (byte-equal to the stack's row, same
    # float32 expressions), so neither the (F+1, H, W) omega stack nor, with a
    # :class:`FrontPartition`, the (F+1, H, W) partition is ever resident here.
    _w_shape = tuple(_weights_f32(w_f).shape)
    if len(_w_shape) != 3:
        raise ValueError(f"w_f must be (F+1, H, W); got {_w_shape}")
    if _w_shape != (F + 1, H, W):
        raise ValueError(
            f"omega shape {_w_shape} != (F+1, H, W) = {(F + 1, H, W)}"
        )
    # Active rows, decided ONCE, full frame, on omega (by branch, never
    # arithmetically): a row runs unless its full-frame omega max is below the
    # threshold. The same empty-row skip as the back pass; keep it.
    rows = [
        j for j in range(F + 1)
        if not (float(front_source_weight_row(
            front_mask, a_f, w_f, j).max()) < conv._EMPTY_SKIP_THRESH)
    ]
    # A direct reader of ``plan["omega"]`` gets the full stack built on first
    # read (cached, one object for every reader); the row buffers rebuild
    # row j through :func:`front_source_weight_row`.
    _release_freed_memory()
    back_out = np.asarray(back_out, dtype=np.float32)

    # The front pass has its own geometry: scaled from the FRONT kernel box,
    # never the back box.
    if pix_scale < 0.95:
        front_scaled = max(3, int(round(Hf * pix_scale)) | 1)
    else:
        front_scaled = Hf
    front_pad = front_scaled // 2

    # Own mirror pad + bright split: each pass computes its own split, so the
    # image is re-padded at the front pad (pf) and the region-aware bright
    # weight recomputed on the front-padded luminance.
    img_padded = np.pad(
        np.asarray(img_lin, dtype=np.float32),
        ((front_pad, front_pad), (front_pad, front_pad), (0, 0)),
        mode="reflect",
    )
    lum_padded = (
        0.2126 * img_padded[..., 0]
        + 0.7152 * img_padded[..., 1]
        + 0.0722 * img_padded[..., 2]
    )
    bright_weight = conv._compute_region_aware_bright_weight(
        lum_padded, bright_thresh,
        bright_pass_region_size, bright_pass_floor, bright_pass_norm_pct,
    )
    bright_mask = bright_weight.astype(np.float32)[..., None]
    # The split products are not kept in memory. The plan holds
    # ``bright_mask`` (the split weight, float32 (Hp, Wp, 1)) and builds
    # ``img_bright``/``img_diffuse`` on read (see the _LazyDict note).
    del lum_padded, bright_weight
    # ``basis_crops`` is used only by the reference executor (the tiled / gpu
    # executors never read it); it is built on first read (cached, so every
    # reader gets the same object) so that the dense (R, H, W) basis (12
    # planes at native) it is cut from never exists on the tiled / gpu paths.

    # Row 0 = the shared focus delta at the front box (applied through the
    # FFT, like the back pass's own slab 0, not as an exact multiplication);
    # rows 1..F = the traced front nodes in file order (never a
    # mirrored/flipped back kernel).
    kf_all = np.zeros((R, F + 1, Hf, Hf), dtype=np.float32)
    kf_all[:, 1:] = kernels_front
    kf_all[:, 0] = conv._make_delta(Hf)

    m = np.asarray(front_mask, dtype=bool)
    b = np.where(m, np.float32(0.0), np.float32(1.0)).astype(np.float32)
    m_f = np.where(m, np.float32(1.0), np.float32(0.0)).astype(np.float32)
    w_f32 = _weights_f32(w_f)
    Hp, Wp = img_padded.shape[:2]


    plan = _LazyDict({
        "R": R, "F": F, "Hf": Hf, "H": H, "W": W, "Hp": Hp, "Wp": Wp,
        "front_scaled": front_scaled, "front_pad": front_pad,
        "pix_scale": pix_scale,
        "radial_frac_map": radial_frac_map, "r_centers": r_centers,
        "wedge_idx": wedge_idx,
        "kf_all": kf_all,
        "rows": rows,
        "img_padded": img_padded, "bright_mask": bright_mask,
        "m": m, "b": b, "m_f": m_f, "w_f32": w_f32,
        "S": S, "S_b": S_b, "back_out": back_out,
        # Read regions: the colour/coverage results are read only on S (this
        # key); the inpaint results only on ``m & (w_f[j] > 0)``, delivered
        # per row by :func:`_front_row_buffers` as ``"region_v2c"``. The
        # tiled / gpu executors take the read regions from here and never
        # derive them again.
        "region_cc": S,
        "bright_stamp_gain": bright_stamp_gain,
        "v2c": v2c,
        # Present only when not "legacy", so the legacy plan keys are unchanged.
        **({"box_parity": box_parity} if box_parity != "legacy" else {}),
    }, {
        # Split products built on read (cached, so every reader gets the
        # identical object), never in memory unless something reads them.
        "img_bright": lambda: img_padded * bright_mask,
        "img_diffuse": lambda: img_padded - img_padded * bright_mask,
        # Lazy (see the notes above).
        "omega": lambda: front_source_weights(front_mask, a_f, w_f),
        "basis_crops": lambda: conv._build_basis_crops(
            radial_frac_map, r_centers, wedge_idx),
    }, cache=True)
    # Row j's omega without the stack (used by _front_row_buffers).
    dict.__setitem__(plan, "omega_row", lambda j: front_source_weight_row(
        front_mask, a_f, w_f, j))
    if v2c:
        # Inpaint: a masked, normalised gather of the BEHIND sources u through
        # the FRONT kernel at each front pixel's own node. The buffers do not
        # depend on the row j (only d_idx / the kernel row change), so the
        # padded buffers are built once here (their hoisted image spectra
        # belong to the reference executor; kernel spectra are computed per
        # call).
        # The behind mask is the CONTINUOUS form u = 1 - m*(1 - a_f), NOT the
        # hard u = 1 - m: a front light over a surface that is itself just in
        # front of focus must get its behind inpaint, so the blur crosses
        # focus continuously (the back-pass step that keeps foreground colour
        # out uses the same form).
        # By branch (np.where), never arithmetic: u is exactly 1.0 outside
        # m even where a_f is not finite (0*NaN would poison u_pad and the
        # FFT), and clip(a_f) on m, which is 1 - m*(1 - a_f) there. The
        # float32 expression below is mirrored byte-for-byte by
        # tests/fixtures/front_truth.inpaint.
        a_f32 = np.clip(np.asarray(a_f, dtype=np.float32), 0.0, 1.0)
        u = np.where(m, a_f32, np.float32(1.0)).astype(np.float32)
        plan["a_f"] = a_f32
        plan["u"] = u
        # The padded inpaint buffers are not kept in the plan. The reference
        # hoists their image spectra once and the tiled/gpu executors build
        # the same bytes per row (the _v2c_* helpers are
        # the single source of truth; the lazy entries below delegate to
        # them, cached, so a direct reader (the stress-truth fixture)
        # still gets the identical (Hp, Wp, 3) float32 arrays).
        plan.set_lazy("u_pad", lambda: np.pad(
            u, ((front_pad, front_pad), (front_pad, front_pad)),
            mode="reflect",
        ))
        plan.set_lazy("up3", lambda: plan["u_pad"][:, :, None])
        # The five inp_* keys share TWO builds. The families are built as
        # triples/pairs by the _v2c_* helpers, so the first read of ANY family
        # member builds the whole family ONCE and caches the siblings into the
        # dict (tests/fixtures/front_stress_truth.py reads
        # inp_full/inp_diff/inp_bright and inp_u3 twice: each read must hit
        # the same object, one build per family).
        def _build_inp_colour():
            _cf, _cd, _cb = _v2c_colour_arrays(plan)
            dict.__setitem__(plan, "inp_full", _cf)
            dict.__setitem__(plan, "inp_diff", _cd)
            dict.__setitem__(plan, "inp_bright", _cb)
            return _cf, _cd, _cb

        def _build_inp_cov():
            _cu3, _cub = _v2c_cov_arrays(plan)
            dict.__setitem__(plan, "inp_u3", _cu3)
            dict.__setitem__(plan, "inp_u_bright", _cub)
            return _cu3, _cub

        plan.set_lazy("inp_full", lambda: _build_inp_colour()[0])
        plan.set_lazy("inp_diff", lambda: _build_inp_colour()[1])
        plan.set_lazy("inp_bright", lambda: _build_inp_colour()[2])
        plan.set_lazy("inp_u3", lambda: _build_inp_cov()[0])
        plan.set_lazy("inp_u_bright", lambda: _build_inp_cov()[1])
    return plan


def _front_row_buffers(plan, j):
    """The shared per-row masked padded buffers, built ONCE per active row of
    the shared loop and streamed (never pre-built for all rows).

    The colour buffers are the front bright/diffuse split masked AFTER the split
    (``img*omega_j``, ``diffuse*omega_j``, ``bright*omega_j``, ``omega_j``
    reflect-padded by ``pf``); the coverage buffers are
    ``(omega_j, omega_j, omega_j | 0 bright)`` (channel 0, L1 only, never
    the stamp: the bright buffers are zero, so the stamp term contributes
    nothing). Under ``_V2C_ENABLED`` the row also carries the inpaint read
    region ``"region_v2c" = m & (w_f[j] > 0)`` for the executor to zero
    outside of (executors never derive it again)."""
    front_pad = plan["front_pad"]
    Hp, Wp = plan["Hp"], plan["Wp"]
    # Row j of omega from the row helper (byte-equal to the stack's
    # row); a hand-built plan that carries only a full ``omega`` still works.
    om_j = (plan["omega_row"](j) if "omega_row" in plan
            else plan["omega"][j])
    om_pad = np.pad(
        om_j, ((front_pad, front_pad), (front_pad, front_pad)),
        mode="reflect",
    )
    om3 = om_pad[..., None]
    ip = plan["img_padded"]
    bm = plan["bright_mask"]

    # The five masked buffers are NOT held by the row dict: each read
    # recomputes them (the colour buffers from the cached split weight:
    # ``img_bright``/``img_diffuse`` are the products ``ip*bm`` and
    # ``ip - ip*bm``, so ``col_*`` here equals ``plan["img_*"] * om3``
    # byte-for-byte) and the CALLER owns the lifetime. A buffer therefore
    # exists only while a local reference (an executor or a scatter call
    # argument) holds it, which gives per-row streaming. NOTE: repeated reads
    # of ONE key return FRESH equal arrays (equal bytes, not the same object),
    # so a consumer that passes one buffer in two argument slots must read the
    # key ONCE and bind a local. The reference executor (its ``cov_img``) and
    # the tiled/gpu executors (their ``_cov_img_buf`` binding) do exactly
    # that; the float64 stress-truth fixture re-reads (two equal objects reach
    # its float64 reference gather, bytes unaffected).
    # Keys stay present (``in``/``keys()``).
    def _cov_img():
        ci = np.empty((Hp, Wp, 3), dtype=np.float32)
        ci[..., 0] = om_pad
        ci[..., 1] = om_pad
        ci[..., 2] = om_pad
        return ci

    def _col_diff():
        # ``(ip - ip*bm) * om3`` in float32, the product formed in place in
        # the difference's own buffer.
        d = ip - ip * bm
        d *= om3
        return d

    def _col_bright():
        b = ip * bm
        b *= om3
        return b

    row = _LazyDict(
        {"om_pad": om_pad},
        {
            "col_full": lambda: ip * om3,
            "col_diff": _col_diff,
            "col_bright": _col_bright,
            "cov_img": _cov_img,
            "cov_bright": lambda: np.zeros((Hp, Wp, 3), dtype=np.float32),
        },
        cache=False,
    )
    if plan["v2c"]:
        # The inpaint read region: the tiled / gpu executors receive this and
        # zero their inpaint outputs OUTSIDE it themselves; they never derive
        # it again. It zeroes the inpaint weight exactly where the composite
        # ignores the row (w_f[j] == 0 on m).
        row["region_v2c"] = plan["m"] & (plan["w_f32"][j] > 0.0)
    return row


def reference_executor(plan, j, row, *, cancel=None):
    """The reference executor: the per-row calls of :func:`front_composite`,
    that is the colour call, the coverage call and, under ``_V2C_ENABLED``, the
    two inpaint calls of one active row. Every call is a
    ``conv._scatter_one_slab_fixed_d_basis`` call reached through the
    ``convolve`` module attribute (so test spies and monkeypatches work), with
    the hoisted image spectra built HERE via ``conv._build_image_fft_state``
    (never in the shared plan: the tiled and gpu engines never hoist) and
    ``slab_support=None`` (the output-side skip is never passed).

    Returns, for row ``j``, the arrays that every executor must return,
    already divided by their own closed-form ``weight_sum``: ``col`` /
    ``col_bright`` (colour), ``cov``
    (``cov_out[..., 0] / max(wsum_v, 1e-8)``) and, under ``_V2C_ENABLED``, the
    combined inpaint colour ``inp_col`` = ``(i_d + i_b) / max(wsum_i, 1e-8)``
    and the inpaint coverage ``inp_cov`` =
    ``v_d[..., 0] / max(wsum_iv, 1e-8)`` (keep these float expressions so the
    reference render stays byte-identical), plus the four raw closed-form
    weight sums ``wsum_c`` / ``wsum_v`` / ``wsum_i`` / ``wsum_iv`` for the
    shared byte-equality checks.

    The reference returns its arrays unmasked: the tail reads the full frame
    and masks only by branch, so no read-region zeroing happens here (the
    tiled / gpu executors zero outside the read region instead).
    """
    import scipy.fft as sp_fft

    from summicron.render import convolve as conv

    H, W = plan["H"], plan["W"]
    F = plan["F"]
    Hf = plan["Hf"]
    front_pad = plan["front_pad"]
    front_scaled = plan["front_scaled"]
    pix_scale = plan["pix_scale"]
    kf_all = plan["kf_all"]
    basis_crops = plan["basis_crops"]
    bright_stamp_gain = plan["bright_stamp_gain"]
    # Passed only when not "legacy", so the legacy call lists are unchanged.
    _pkw = ({"box_parity": plan["box_parity"]}
            if "box_parity" in plan else {})

    col_full = row["col_full"]
    col_diff = row["col_diff"]
    col_bright = row["col_bright"]
    fft_c = conv._build_image_fft_state(
        col_full, col_diff, col_bright, front_scaled
    )
    # The masked buffers exist only to build their spectra: with fft_state
    # given, the hoisted branch of convolve._apply_kernel never reads them,
    # so free all three now, before the per-call output allocations below.
    del col_full, col_diff, col_bright
    # delta_weight_sum and the coverage/inpaint bright outputs are never
    # returned, so one shared scratch per executor call replaces four
    # full-frame arrays.
    dws_scratch = np.zeros((H, W), dtype=np.float32)
    ob_scratch = np.zeros((H, W, 3), dtype=np.float32)
    out_d = np.zeros((H, W, 3), dtype=np.float32)
    out_b_d = np.zeros((H, W, 3), dtype=np.float32)
    wsum_c = np.zeros((H, W), dtype=np.float32)
    with sp_fft.set_workers(-1):
        conv._scatter_one_slab_fixed_d_basis(
            d_idx=j,
            img_diffuse_pad=None,  # the hoisted path (fft_state) ignores it
            img_bright_pad=None,   # same
            img_full_pad=None,     # same
            kernels=kf_all,
            defocus_ratios=np.arange(F + 1, dtype=np.float64),
            radial_frac_map=plan["radial_frac_map"],
            r_centers=plan["r_centers"], wedge_idx=plan["wedge_idx"],
            kH=Hf, kW=Hf, pad=front_pad, pix_scale=pix_scale,
            scaled_ksize=front_scaled,
            H=H, W=W,
            output=out_d, output_bright=out_b_d,
            weight_sum=wsum_c, delta_weight_sum=dws_scratch,
            cancel=cancel,
            fft_state=fft_c,
            bright_stamp_gain=bright_stamp_gain,
            slab_support=None,  # the output-side skip is never passed
            basis_crops=basis_crops,
            **_pkw,
        )
    del fft_c  # colour spectra are done: free before the coverage set
    _release_freed_memory()
    wc = np.maximum(wsum_c, np.float32(1e-8))
    for c in range(3):
        out_d[:, :, c] /= wc
        out_b_d[:, :, c] /= wc
    # Coverage: the same call on (omega_j, omega_j, omega_j | 0 bright),
    # channel 0, always the L1 kernel, never the stamp (the bright
    # buffers are 0, so the stamp term contributes nothing), and its own
    # fft_state over the masked buffers.
    cov_img = row["cov_img"]
    cov_bright = row["cov_bright"]
    fft_v = conv._build_image_fft_state(
        cov_img, cov_img, cov_bright, front_scaled
    )
    del cov_img, cov_bright  # spectra are built: the buffers are not needed
    cov_out = np.zeros((H, W, 3), dtype=np.float32)
    wsum_v = np.zeros((H, W), dtype=np.float32)
    with sp_fft.set_workers(-1):
        conv._scatter_one_slab_fixed_d_basis(
            d_idx=j,
            img_diffuse_pad=None,  # the hoisted path (fft_state) ignores it
            img_bright_pad=None,   # same
            img_full_pad=None,     # same
            kernels=kf_all,
            defocus_ratios=np.arange(F + 1, dtype=np.float64),
            radial_frac_map=plan["radial_frac_map"],
            r_centers=plan["r_centers"], wedge_idx=plan["wedge_idx"],
            kH=Hf, kW=Hf, pad=front_pad, pix_scale=pix_scale,
            scaled_ksize=front_scaled,
            H=H, W=W,
            output=cov_out, output_bright=ob_scratch,
            weight_sum=wsum_v, delta_weight_sum=dws_scratch,
            cancel=cancel,
            fft_state=fft_v,
            bright_stamp_gain=bright_stamp_gain,
            slab_support=None,
            basis_crops=basis_crops,
            **_pkw,
        )
    del fft_v  # coverage spectra are done: only the two hoisted inpaint
    # states stay in memory across the rows.
    _release_freed_memory()
    result = {
        "col": out_d,
        "col_bright": out_b_d,
        "wsum_c": wsum_c,
        "cov": cov_out[..., 0] / np.maximum(wsum_v, np.float32(1e-8)),
        "wsum_v": wsum_v,
    }
    del cov_out  # the quotient owns the coverage result now
    if plan["v2c"]:
        # Inpaint: continuous mask u = 1 - m*(1 - a_f) at node j, through the
        # SAME scatter machinery as the colour/coverage calls above: colour on
        # (img*u, diffuse*u, bright*u) (the front split masked AFTER
        # the split), coverage on (u, u, u | 0 bright), L1, channel 0,
        # each divided by its OWN closed-form weight_sum. The
        # output-pixel weight is the front partition w_f[j] restricted
        # to m (never omega, never a folded back-kernel lookup); that
        # multiply lives in the shared accumulation.
        # The inpaint image spectra do not depend on the row, so the reference
        # executor hoists them once and caches them in the plan (hoisting
        # belongs to the reference executor, not the shared plan).
        # The two hoisted states cost ``_v2c_spectra_bytes`` together
        # (2.1 GiB at native), in memory across every row. Above the cap they
        # are built just before the call that reads them and dropped right
        # after it (same bytes, 18 more rfft2 per row, one state in memory at
        # a time); at or below the cap they are cached across rows.
        _v2c_bytes = _v2c_spectra_bytes(plan, front_scaled)
        _keep = _v2c_bytes <= _V2C_SPECTRA_CACHE_BYTES
        cache = plan.setdefault("_reference_state", {}) if _keep else {}

        def _ensure_fft_ci():
            if "fft_ci" not in cache:
                _cf, _cd, _cb = _v2c_colour_arrays(plan)
                cache["fft_ci"] = conv._build_image_fft_state(
                    _cf, _cd, _cb, front_scaled)
                del _cf, _cd, _cb
                _release_freed_memory()
            return cache["fft_ci"]

        def _ensure_fft_cv():
            if "fft_cv" not in cache:
                _u3, _ub = _v2c_cov_arrays(plan)
                cache["fft_cv"] = conv._build_image_fft_state(
                    _u3, _u3, _ub, front_scaled)
                del _u3, _ub
                _release_freed_memory()
            return cache["fft_cv"]

        fft_ci = _ensure_fft_ci()
        i_d = np.zeros((H, W, 3), dtype=np.float32)
        i_b = np.zeros((H, W, 3), dtype=np.float32)
        wsum_i = np.zeros((H, W), dtype=np.float32)
        with sp_fft.set_workers(-1):
            conv._scatter_one_slab_fixed_d_basis(
                d_idx=j,
                img_diffuse_pad=None,  # the hoisted path ignores them
                img_bright_pad=None,   # same
                img_full_pad=None,     # same
                kernels=kf_all,
                defocus_ratios=np.arange(F + 1, dtype=np.float64),
                radial_frac_map=plan["radial_frac_map"],
                r_centers=plan["r_centers"], wedge_idx=plan["wedge_idx"],
                kH=Hf, kW=Hf, pad=front_pad, pix_scale=pix_scale,
                scaled_ksize=front_scaled,
                H=H, W=W,
                output=i_d, output_bright=i_b,
                weight_sum=wsum_i, delta_weight_sum=dws_scratch,
                cancel=cancel,
                fft_state=fft_ci,
                bright_stamp_gain=bright_stamp_gain,
                slab_support=None,
                basis_crops=basis_crops,
                **_pkw,
            )
        if not _keep:
            del fft_ci
            cache.pop("fft_ci", None)
            _release_freed_memory()
        fft_cv = _ensure_fft_cv()
        v_d = np.zeros((H, W, 3), dtype=np.float32)
        wsum_iv = np.zeros((H, W), dtype=np.float32)
        with sp_fft.set_workers(-1):
            conv._scatter_one_slab_fixed_d_basis(
                d_idx=j,
                img_diffuse_pad=None,  # the hoisted path ignores them
                img_bright_pad=None,   # same
                img_full_pad=None,     # same
                kernels=kf_all,
                defocus_ratios=np.arange(F + 1, dtype=np.float64),
                radial_frac_map=plan["radial_frac_map"],
                r_centers=plan["r_centers"], wedge_idx=plan["wedge_idx"],
                kH=Hf, kW=Hf, pad=front_pad, pix_scale=pix_scale,
                scaled_ksize=front_scaled,
                H=H, W=W,
                output=v_d, output_bright=ob_scratch,
                weight_sum=wsum_iv, delta_weight_sum=dws_scratch,
                cancel=cancel,
                fft_state=fft_cv,
                bright_stamp_gain=bright_stamp_gain,
                slab_support=None,
                basis_crops=basis_crops,
                **_pkw,
            )
        if not _keep:
            del fft_cv
            cache.pop("fft_cv", None)
            _release_freed_memory()
        # Keep these float expressions, (i_d + i_b) / max(wsum_i, 1e-8), so
        # the reference render stays byte-identical.
        result["inp_col"] = (i_d + i_b) / np.maximum(
            wsum_i, np.float32(1e-8))[:, :, None]
        del i_d, i_b  # the quotient owns the inpaint colour now
        result["wsum_i"] = wsum_i
        result["inp_cov"] = v_d[..., 0] / np.maximum(
            wsum_iv, np.float32(1e-8))
        del v_d
        result["wsum_iv"] = wsum_iv
    return result


# The reference executor caches the two hoisted inpaint image-spectrum
# states across rows only while both fit in this many bytes (they are built
# per call above it; the bytes are the same either way).
_V2C_SPECTRA_CACHE_BYTES = 1 << 30


def _v2c_spectra_bytes(plan, front_scaled):
    """Bytes of the two hoisted inpaint states (2 states x 3 spectra x 3
    channels, complex64, full-convolution shape; the next-fast-len padding
    only adds to it, so this is a lower bound)."""
    fh = int(plan["Hp"]) + int(front_scaled) - 1
    fw = int(plan["Wp"]) + int(front_scaled) - 1
    return fh * (fw // 2 + 1) * 8 * 18


def _front_tail(plan, C_F, A_F, col_i, cov_i, B_m, active_nodes):
    """The shared composite tail: ``t``, ``B_prime``, under ``_V2C_ENABLED``
    the ramp ``r``, ``mrc``, ``bc``, ``B_i``, ``num``, ``den`` (else the form
    without inpaint), then ``out = num / max(den, eps)`` and the
    ``np.where(S, out, back_out)`` branch copy. No checks, printed lines or
    stats here: the caller owns those.
    """
    H, W = plan["H"], plan["W"]
    b = plan["b"]
    m_f = plan["m_f"]
    back_out = plan["back_out"]
    S = plan["S"]
    S_b = plan["S_b"]
    # --- Composite (front over back, with inpaint). -------------------------
    # t = max(0, 1 - A_F) keeps the behind weight non-negative where front
    # depths overlap (A_F > 1); a bare `1.0 - A_F` goes negative there.
    t = np.maximum(1.0 - A_F, np.float32(0.0))
    if B_m is not None:
        B_prime = np.where(S_b[:, :, None], np.asarray(B_m, np.float32), back_out)
    else:
        B_prime = back_out
    if plan["v2c"]:
        # With inpaint: bc = b + m*r*cov_i with the continuous ramp
        # r = _inpaint_ramp(cov_i); the behind image inside
        # m is B_i = col_i / max(cov_i, _V2B_COV_FLOOR) (outside m B' stays
        # B_m on S_b, else back_out). The output outside S is the same
        # byte copy by branch, unchanged.
        r = _inpaint_ramp(cov_i)
        mrc = (m_f * r * cov_i).astype(np.float32)
        bc = (b + mrc).astype(np.float32)
        B_i = (col_i / np.maximum(
            cov_i, np.float32(_V2B_COV_FLOOR))[:, :, None]).astype(np.float32)
        num = C_F + t[:, :, None] * (
            b[:, :, None] * B_prime + mrc[:, :, None] * B_i)
        den = A_F + t * bc
    else:
        # Inpaint disabled (_V2C_ENABLED False, used by tests): exactly the
        # composite without inpaint, byte-for-byte; the gathers never ran.
        tb = (t * b).astype(np.float32)
        num = C_F + tb[:, :, None] * B_prime
        den = A_F + tb
        cov_i = np.zeros((H, W), dtype=np.float32)
        B_i = np.zeros((H, W, 3), dtype=np.float32)
        bc = b
    out = num / np.maximum(den, np.float32(_FRONT_EPS))[:, :, None]
    out = out.astype(np.float32)
    # Outside S: byte copy of the back output, by branch (np.where on the
    # mask, never arithmetic).
    out = np.where(S[:, :, None], out, back_out)

    return {
        "out": out,
        "C_F": C_F,
        "A_F": A_F,
        "den": den,
        "B_prime": B_prime,
        "cov_i": cov_i,
        "B_i": B_i,
        "bc": bc,
        "active_front_slabs": active_nodes,
        "front_scaled": plan["front_scaled"],
    }


def front_composite(
    *, front_mask, img_lin, back_out, a_f, w_f, front_block,
    B_m, S_b, S,
    radial_frac_map, r_centers, wedge_idx, pix_scale, H, W,
    bright_thresh, bright_pass_region_size, bright_pass_floor,
    bright_pass_norm_pct, bright_stamp_gain, cancel=None,
    executor=None, box_parity="legacy",
):
    """Lay the blurred foreground over the back-focus render.

    ONE additive front group, with field weights at the OUTPUT (the
    basis/wedge selection of ``_scatter_one_slab_fixed_d_basis`` indexes the
    output pixel): per row ``j`` with ``max(omega_j) >= _EMPTY_SKIP_THRESH``
    (rows below it are skipped) the colour call runs on the front
    bright/diffuse split masked AFTER the split (buffers ``img_f*omega_j``,
    ``diffuse_f*omega_j``, ``bright_f*omega_j``, ``omega_j`` reflect-padded by
    ``pf``) and the coverage call on ``(omega_j, omega_j, omega_j | 0 bright)``
    (L1 kernel only, never the stamp; channel 0). Both are divided by that
    call's own closed-form ``weight_sum`` (never a convolved wsum; the two
    weight sums are byte-equal per slab, which is checked here). Row 0 is the
    shared delta at Hf (``_make_delta``), rows 1..F the traced front nodes in
    file order; radial bins and angle wedges (8 hard wedges, or the blended
    angles) as in the back pass, and ``slab_support`` is never passed.

    The composite uses ``t = max(0, 1 - A_F)`` and ``eps = _FRONT_EPS``:

        ``out = (C_F + t*b*B') / max(A_F + t*b, eps)``

    with ``b = 1 - m`` and ``B'`` = ``B_m`` on ``S_b`` (elsewhere ``back_out``,
    by ``np.where`` copy). It is evaluated only on ``S``; outside ``S`` the
    output is ``back_out`` by ``np.where`` (a branch, never arithmetic). With
    occlusion compositing on, the caller passes ``B_m=None`` (the back render
    is not rebuilt without the foreground colour in that mode).

    With the module flag ``_V2C_ENABLED`` True (the default) every front
    row that runs the colour pass also runs the inpaint gather: the masked
    buffers use the continuous behind mask ``u = 1 - m*(1 - a_f)``
    (branch-built, exactly 1.0 outside m; reflect-padded by ``pf``) and go
    through the FRONT kernel
    at node ``j``, colour on ``(img*u, diffuse*u,
    bright*u)`` and coverage on ``(u, u, u | 0 bright)``, each divided by its
    own closed-form ``weight_sum``, weighted at the OUTPUT pixel by ``m *
    w_f[j]`` (the front partition directly, never omega, never a folded
    back-kernel lookup). Then ``B_i = col_i / max(cov_i, _V2B_COV_FLOOR)``,
    the continuous ramp ``r = _inpaint_ramp(cov_i)`` and ``bc = b +
    m*r*cov_i`` replace the bare ``b``:

        ``out = (C_F + t*(b*B' + m*r*cov_i*B_i)) / max(A_F + t*bc, eps)``

    ``_V2C_ENABLED = False`` skips the gathers entirely and reproduces the
    composite without inpaint byte-exactly.

    The composite is split into ONE shared plan (:func:`_front_plan`, built
    exactly once per render), a pluggable per-row executor and ONE shared
    tail (:func:`_front_tail`). ``executor`` is called as
    ``executor(plan, j, row, cancel=cancel)`` for every active row, where
    ``row`` holds the shared per-row masked buffers
    (:func:`_front_row_buffers`) and the executor returns the per-row arrays
    divided by their own closed-form weight sum plus the raw weight sums for
    the checks (see :func:`reference_executor`). ``executor=None`` (the
    default) resolves at CALL time to the module attribute
    :func:`reference_executor`; the tiled and gpu engines pass their own.

    Returns a dict: ``out`` (float32, the composite on S and a byte copy of
    ``back_out`` outside it), ``C_F``, ``A_F``, ``den`` (un-clamped ``A_F +
    t*bc``, ``A_F + t*b`` without inpaint), ``B_prime``, ``cov_i``/``B_i``/
    ``bc`` (float32; all zero / ``b`` without inpaint),
    ``active_front_slabs`` (rows j >= 1 passing the omega skip) and
    ``front_scaled``. No checks on the result, printed lines or stats here:
    the caller owns those. The ``convolve`` import is lazy so this module stays
    a numpy-only leaf at import time.
    """
    if executor is None:
        executor = reference_executor
    _v2c = bool(_V2C_ENABLED)
    plan = _front_plan(
        front_mask=front_mask, img_lin=img_lin, back_out=back_out, a_f=a_f,
        w_f=w_f, front_block=front_block, S_b=S_b, S=S,
        radial_frac_map=radial_frac_map, r_centers=r_centers,
        wedge_idx=wedge_idx, pix_scale=pix_scale, H=H, W=W,
        bright_thresh=bright_thresh,
        bright_pass_region_size=bright_pass_region_size,
        bright_pass_floor=bright_pass_floor,
        bright_pass_norm_pct=bright_pass_norm_pct,
        bright_stamp_gain=bright_stamp_gain,
        v2c=_v2c,
        **({"box_parity": box_parity} if box_parity != "legacy" else {}),
    )

    C_F = np.zeros((H, W, 3), dtype=np.float32)
    A_F = np.zeros((H, W), dtype=np.float32)
    active_nodes = 0
    if _v2c:
        col_i = np.zeros((H, W, 3), dtype=np.float32)
        cov_i = np.zeros((H, W), dtype=np.float32)
    else:
        col_i = None
        cov_i = None
    for j in plan["rows"]:
        if j >= 1:
            active_nodes += 1
        row = _front_row_buffers(plan, j)
        arrays = executor(plan, j, row, cancel=cancel)
        # The weight sums of the two calls are byte-equal per slab (they
        # depend only on the radial basis / wedge masks). This is checked for
        # every executor's own closed-form weight sums.
        if arrays["wsum_c"].tobytes() != arrays["wsum_v"].tobytes():
            raise RuntimeError(
                f"Gate FAIL: front weight_sum mismatch in slab {j} "
                "(colour vs coverage call)"
            )
        C_F += arrays["col"]
        C_F += arrays["col_bright"]
        A_F += arrays["cov"]
        if _v2c:
            # The weight sums of the two inpaint calls are byte-equal per
            # slab, by the same argument (they depend only on the
            # radial basis / wedge masks, not on the buffers).
            if arrays["wsum_i"].tobytes() != arrays["wsum_iv"].tobytes():
                raise RuntimeError(
                    f"Gate FAIL: V2c weight_sum mismatch in slab {j} "
                    "(inpaint colour vs coverage call)"
                )
            # The output-pixel weight is the front partition w_f[j]
            # restricted to m (never omega); the wj multiply stays in the
            # shared accumulation.
            wj = (plan["m_f"] * plan["w_f32"][j]).astype(np.float32)
            col_i += wj[:, :, None] * arrays["inp_col"]
            cov_i += wj * arrays["inp_cov"]
        # Drop the row's per-call result arrays (and the row dict itself,
        # rebound next iteration) before the next row builds.
        del arrays
        _release_freed_memory()  # return the row's freed pages
    # Free the row reference and the hoisted inpaint image spectra (~18
    # front spectra, ~2 GiB at native) before the composite tail allocates
    # its temporaries; the tail reads only the plan scalars/masks and the
    # accumulators.
    row = None
    plan.pop("_reference_state", None)

    return _front_tail(plan, C_F, A_F, col_i, cov_i, B_m, active_nodes)
