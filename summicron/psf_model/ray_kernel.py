"""Ray-trace spot diagram -> render kernel helpers (Section 24, numpy only).

Convention (verified end to end by ``tests/unit/test_raytrace_orientation.py``):
the renderer's meridian kernel has its OUTWARD direction toward decreasing row
(up). ``OUTWARD_ROW_SIGN`` encodes this: outward mass sits at
``row = centre + OUTWARD_ROW_SIGN * d_out / pitch``. Columns are tangential:
``col = centre + d_tan / pitch``.

This module must not import optiland; the tracer scripts feed it plain arrays.

The schema-v2 helpers at the bottom of this module (``SCHEMA_VERSION_V2``,
``assemble_front_block``, :func:`validate_v2`, :func:`signed_view`) are
numpy-only (plus stdlib ``hashlib``): the builder and the s34 fork can
import and copy them without optiland, scipy or the render package.
"""
from __future__ import annotations

import hashlib

import numpy as np

OUTWARD_ROW_SIGN = -1
KERNEL_SIZE = 183
SCHEMA_VERSION = "1.0"

# Tensor axes (schema constants; inlined, bit-identical to the shipped artifacts).
OBJECT_DISTANCES_M = np.array([
    0.7, 0.9787938582686772, 1.3686248814064048, 1.9137166117061226,
    2.6759058085781366, 3.741657386773941, 5.231873242742804,
    7.315607710338405, 10.2292455662603, 14.303318192825259, 20.0,
], dtype=np.float64)
DEFOCUS_RATIOS = np.linspace(0, 1, 11)
# Equal-area annulus edges on the normalised field radius (R = 12 bins).
RADIAL_EDGES = np.array([
    0.0, 0.15075567228888181, 0.30151134457776363, 0.4264014327112209,
    0.5222329678670935, 0.6030226891555273, 0.674199862463242,
    0.7385489458759964, 0.7977240352174656, 0.8528028654224418,
    0.9045340337332909, 0.9534625892455924, 1.0,
], dtype=np.float64)


def make_delta(size: int = KERNEL_SIZE) -> np.ndarray:
    """Exact centred single-pixel delta, float64, L1 = 1."""
    k = np.zeros((size, size), dtype=np.float64)
    k[size // 2, size // 2] = 1.0
    return k


def rays_to_kernel(d_out_mm, d_tan_mm, pitch_mm: float, size: int = KERNEL_SIZE,
                   return_outside: bool = False):
    """Bilinear-splat weight-1 rays into a ``(size, size)`` float64 kernel.

    ``d_out_mm``: radial (outward-positive) displacement from the centring
    reference; ``d_tan_mm``: tangential displacement. Sub-pixel weight that
    would land outside the box is dropped and counted: the returned kernel is
    renormalised to L1 = 1 over the in-box energy, and ``outside`` (the
    dropped fraction of total ray weight, in [0, 1]) is returned when
    ``return_outside=True``. No blur is applied.
    """
    d_out = np.asarray(d_out_mm, dtype=np.float64).ravel()
    d_tan = np.asarray(d_tan_mm, dtype=np.float64).ravel()
    if d_out.shape != d_tan.shape:
        raise ValueError("d_out_mm and d_tan_mm must have the same length")
    if not (pitch_mm > 0 and np.isfinite(pitch_mm)):
        raise ValueError("pitch_mm must be positive finite")
    if size < 3 or size % 2 == 0:
        raise ValueError("size must be odd and >= 3")
    n = d_out.size
    if n == 0:
        raise ValueError("no rays")
    if not (np.all(np.isfinite(d_out)) and np.all(np.isfinite(d_tan))):
        raise ValueError("non-finite ray displacement")
    c = size // 2
    row = c + OUTWARD_ROW_SIGN * d_out / pitch_mm
    col = c + d_tan / pitch_mm
    r0 = np.floor(row)
    c0 = np.floor(col)
    fr = row - r0
    fc = col - c0
    r0 = r0.astype(np.int64)
    c0 = c0.astype(np.int64)
    acc = np.zeros(size * size, dtype=np.float64)
    inside_w = 0.0
    for dr, wr in ((0, 1.0 - fr), (1, fr)):
        for dc, wc in ((0, 1.0 - fc), (1, fc)):
            rr = r0 + dr
            cc = c0 + dc
            w = wr * wc
            ok = (rr >= 0) & (rr < size) & (cc >= 0) & (cc < size)
            if ok.any():
                np.add.at(acc, rr[ok] * size + cc[ok], w[ok])
                inside_w += float(w[ok].sum())
    outside = max(0.0, 1.0 - inside_w / n)
    if inside_w <= 0:
        raise ValueError("all ray energy fell outside the kernel box")
    k = (acc / acc.sum()).reshape(size, size)
    return (k, outside) if return_outside else k


def shape_metrics(kernel) -> tuple[float, float]:
    """``(core_aspect, tail)`` of a kernel.

    core_aspect = sqrt(I_rr / I_tt) over pixels inside the 90 %-energy radius
    about the centroid (rr along axis 0 = radial, tt along axis 1).
    tail = third standardised moment along axis 0 over all energy, sign
    converted so that positive = OUTWARD (per ``OUTWARD_ROW_SIGN``).
    """
    k = np.asarray(kernel, dtype=np.float64)
    if k.ndim != 2:
        raise ValueError("kernel must be 2-D")
    total = k.sum()
    if not total > 0:
        raise ValueError("kernel has no energy")
    w = k / total
    ys, xs = np.indices(k.shape, dtype=np.float64)
    cy = float((w * ys).sum())
    cx = float((w * xs).sum())
    dy = ys - cy
    dx = xs - cx
    dist = np.hypot(dy, dx)
    order = np.argsort(dist.ravel(), kind="stable")
    cum = np.cumsum(w.ravel()[order])
    idx = min(int(np.searchsorted(cum, 0.9)), cum.size - 1)
    r90 = dist.ravel()[order][idx]
    m = dist <= r90
    irr = float((w[m] * dy[m] ** 2).sum())
    itt = float((w[m] * dx[m] ** 2).sum())
    aspect = float(np.sqrt(irr / itt)) if itt > 0 else float("inf")
    var = float((w * dy ** 2).sum())
    if var > 0:
        skew = float((w * dy ** 3).sum()) / var ** 1.5
    else:
        skew = 0.0
    return aspect, float(OUTWARD_ROW_SIGN * skew)


def assemble_tensor(kernels, meta: dict | None = None) -> dict:
    """Pack ``(R, D, size, size)`` kernels + metadata into an npz-ready dict.

    d0 is forced to an exact centred delta (``delta_guard_applied=True``,
    always: a caller meta value is discarded). ``kernels`` in meta raises. An all-zero
    d >= 1 kernel raises ValueError naming (r, d).
    ``object_distances_m``, ``defocus_ratios`` and ``radial_edges`` default to
    the module constants above. Every other ``meta`` entry (e.g.
    ``transmission``, ``fu``, ``lens_citation``, ``prescription_variant``) is
    stored as a numpy array. Values are float32 kernels + numpy scalars so
    ``np.savez_compressed`` -> ``convolve.load_tensor`` works (allow_pickle=False).
    """
    meta = dict(meta or {})
    reserved = sorted({"kernels"} & set(meta))
    if reserved:
        raise ValueError(f"meta keys are schema-reserved: {reserved}")
    k = np.asarray(kernels)
    if k.ndim != 4 or k.shape[2] != k.shape[3] or k.shape[2] % 2 == 0:
        raise ValueError(f"kernels must be (R, D, n, n) with odd n; got {k.shape}")
    R, D, size, _ = k.shape
    if not np.all(np.isfinite(k)):
        raise ValueError("kernels contain non-finite values")
    if np.any(k < 0):
        raise ValueError("kernels contain negative values")
    k32 = k.astype(np.float32).copy()
    k32[:, 0] = make_delta(size).astype(np.float32)
    sums = k32[:, 1:].sum(axis=(2, 3), dtype=np.float64)
    if not np.all(sums > 0):
        r_, d_ = np.argwhere(~(sums > 0))[0]
        raise ValueError(f"kernel (r={r_}, d={d_ + 1}) has no energy (all zero); cannot L1-normalise")
    k32[:, 1:] /= k32[:, 1:].sum(axis=(2, 3), keepdims=True, dtype=np.float64).astype(np.float32)

    defaults = {
        "object_distances_m": OBJECT_DISTANCES_M,
        "defocus_ratios": DEFOCUS_RATIOS,
        "radial_edges": RADIAL_EDGES,
    }
    out = {"kernels": k32}
    for key, dflt in defaults.items():
        out[key] = np.asarray(meta.pop(key, dflt), dtype=np.float64)
    if out["radial_edges"].shape != (R + 1,):
        raise ValueError(f"radial_edges length {out['radial_edges'].shape} != R+1={R + 1}")
    if out["object_distances_m"].shape != (D,) or out["defocus_ratios"].shape != (D,):
        raise ValueError(f"object_distances_m/defocus_ratios must have length D={D}")

    fixed = {
        "schema_version": np.array(SCHEMA_VERSION),
        "corpus_ref_long_edge": np.array(5712, dtype=np.int64),
        "focus_distance_m": np.array(0.7),
        "wavelength_nm": np.array(550.0),
        "otf_norm_applied": np.array(False),
        "delta_guard_applied": np.array(True),
    }
    # Forced schema values win: a caller value for delta_guard_applied is discarded
    # (d0 is always forced to a delta, so it is always True).
    meta.pop("delta_guard_applied", None)
    for key, v in fixed.items():
        out[key] = v if key == "delta_guard_applied" else np.asarray(meta.pop(key, v))
    for key, v in meta.items():
        if v is None:
            continue
        out[key] = np.asarray(v)
    return out


def save_tensor(path, tensor_dict: dict) -> None:
    """``np.savez_compressed`` (lossless) the dict from :func:`assemble_tensor` (loadable by ``load_tensor``)."""
    np.savez_compressed(str(path), **tensor_dict)


# ---------------------------------------------------------------------------
# Schema v2 (s35 front-of-focus, layout L-sep; locked-spec-s35.md §2)
#
# v2 keeps every v1 key with its v1 meaning and bytes (the back block stays
# byte-identical to v1 — build gate G-B) and adds a separate front block with
# its own box. The signed view is the s34 index map (spec §2): signed index
# i < 10 -> kernels[:, 10 - i] (far ... near back nodes), i == 10 ->
# kernels[:, 0] (the shared focus delta), i > 10 -> kernels_front[:, i - 11]
# (near the focus ... nearest object).
# ---------------------------------------------------------------------------

SCHEMA_VERSION_V2 = "2.0"
FOCUS_INDEX_V2 = 10                  # shared focus delta in the signed view
N_BACK_V2 = FOCUS_INDEX_V2 + 1       # 11 back nodes: [focus delta, 10 traced nodes]; the grid is read from the file
MIN_FRONT_BOX_V2 = 183               # E10: front box sized to the PSF, floored at the v1 box
_V2_MIN_VALUE = -1e-6                # §2 kernel floor (same floor as the v1 loader)
_V2_L1_TOL = 1e-6                    # per-node float32 L1 = 1 tolerance (the v1 G-T tolerance; audit round 1)
_V2_DIOPTER_TOL = 1e-9               # §2 distance/diopter consistency tolerance (abs, D)
_V2_Q2C_LABEL_TOL = 1e-9             # front_defocus_ratios vs the Q2c-b back-curve labels

# E10 step 1: outside-crop mass at or below this counts as zero, matching the
# allclose(atol=1e-9, rtol=0) arm of the copy check (review-A1 fix 3).
_E10_OUTSIDE_EPS = 1e-9

# E10 prefilter (audit round 1): max, sum and the sorted value multiset are
# invariant under every dihedral orientation, and elementwise equality within
# 1e-9 implies the same statistics agree within N * 1e-9 in exact arithmetic.
# The bounds carry 2x slack so float32 comparison round-off can never filter
# out a true copy (allclose computes its difference in float32). Stats are
# accumulated in float64: a float32 sum over a rotated array changes
# accumulation order and its round-off could exceed the bound.
_E10_PREFILTER_MAX = 2e-9                 # |max(a) - max(b)| ceiling
_E10_PREFILTER_SUM = 2e-9                 # |sum(a) - sum(b)| <= N * this
_E10_PREFILTER_SORTED = 2e-9              # max |sorted(a) - sorted(b)| ceiling

# §2 table: front_build is provenance text; the release privacy scan reads
# npz strings, so no filesystem-path spelling may appear (review-A1 fix 2).
# Identity/host detection stays in scripts/release/privacy_gate.py.
_FRONT_BUILD_FORBIDDEN = ("/", "\\", "~", "%", "$")

_V2_REQUIRED_KEYS = (
    "schema_version", "kernels", "object_distances_m", "defocus_ratios",
    "radial_edges", "focus_distance_m", "delta_guard_applied",
    "kernels_front", "front_signed_diopters", "front_object_distances_m",
    "front_defocus_ratios", "front_kernel_box", "signed_diopters",
    "focus_index", "kernels_sha256", "kernels_front_sha256",
    "front_build", "front_transmission", "front_transmission_nominal_disc",
    "front_pixel_pitch_um",
)

# The full dihedral group D4 (audit round 1: the E10 prose forbids a front
# node that is "mirrored, flipped, rotated or reused", i.e. all 8
# orientations, not only the four §1 E10 step 2 lists). np.rot90(a) ==
# a.T[::-1, :], so the transpose-based entries complete the table with no
# duplicates.
_E10_ORIENTATIONS = (
    ("identity", lambda a: a),
    ("flipud", lambda a: a[::-1, :]),
    ("fliplr", lambda a: a[:, ::-1]),
    ("rot180", lambda a: a[::-1, ::-1]),
    ("transpose", lambda a: a.T),
    ("rot90", lambda a: a.T[::-1, :]),
    ("rot270", lambda a: a.T[:, ::-1]),
    ("anti-transpose", lambda a: a.T[::-1, ::-1]),
)


def array_sha256(arr) -> str:
    """sha256 of a kernel array's raw bytes.

    The repo recipe (mirrors the frozen ``scripts/s35/_s35common.kernels_sha256``):
    ``ascontiguousarray`` of the stored dtype, no cast — so a non-float32
    storage dtype must be rejected before hashing (``validate_v2`` does).
    """
    return hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()


def _npz_entries(npz):
    """Normalise an open NpzFile or a mapping to ``(files, get)``.

    The caller opens the file (this module never reads from disk).
    """
    files = npz.files if hasattr(npz, "files") else npz.keys()
    return list(files), (lambda k: npz[k])


def _ascii_scalar(value) -> str:
    """Decode a stored npz string scalar (``<U`` or ``S`` dtype) to ``str``."""
    item = np.asarray(value).item()
    return item.decode() if isinstance(item, bytes) else str(item)


def _e10_copy_label(crop, small):
    """E10 orientation label under which ``crop`` is a copy of ``small``, else None.

    Equal under ``allclose(atol=1e-9, rtol=0)`` (spec §1 E10 step 2/3);
    byte-equality is the atol=0 subset of that arm, so no separate
    ``array_equal`` check is needed (review-A1 fix 5). ``crop`` and ``small``
    share the smaller box. Checked under all eight dihedral orientations
    (``_E10_ORIENTATIONS``; audit round 1).
    """
    for label, flip in _E10_ORIENTATIONS:
        cand = flip(crop)
        if np.allclose(cand, small, rtol=0.0, atol=1e-9):
            return label
    return None


def _e10_non_copy_check(kernels, kernels_front) -> None:
    """E10 byte-level non-copy check (locked-spec-s35.md §1 E10).

    For every pair (front node (r_f, k), back node (r_b, d >= 1)) over ALL
    radial bins — all pairs, not only matched |ΔD| and not only the same r
    (audit round 1: the E10 prose forbids a front node "reused" from any
    back node); d == 0 is the shared focus delta. Centre-crop the larger
    kernel to the smaller box; a larger kernel with mass above
    ``_E10_OUTSIDE_EPS`` outside the crop cannot be a copy (values at or
    below the threshold count as zero, matching the allclose arm —
    review-A1 fix 3). Reject when any of the eight dihedral orientations is
    equal under ``allclose(atol=1e-9, rtol=0)``.

    An orientation-invariant necessary-condition prefilter
    (``_E10_PREFILTER_*``: max, sum, sorted values — all invariant under the
    dihedral group, with 2x slack over the allclose bound) runs on float64
    statistics before the 8-orientation scan; the sorted-values multiset is
    materialised lazily, only for pairs the scalar stage cannot exclude, so
    real tensors cost no allclose at all (audit round 1 timing rule: v2
    load_tensor within +0.1 s of the pre-audit 0.44-0.57 s).
    """
    R, D, n_back, _ = (int(x) for x in kernels.shape)
    _, F, n_front, _ = (int(x) for x in kernels_front.shape)
    n_elem = min(n_front, n_back) ** 2

    def _reject(rf, k, rb, d, label):
        raise ValueError(
            f"kernels_front[r={rf}, k={k}] equals back kernels[r={rb}, d={d}] "
            f"after centre-crop under orientation '{label}' (E10 non-copy check)"
        )

    def _stats(a):
        # max is exact (a stored element; np.amax takes no dtype keyword);
        # the sum must accumulate in float64: a float32 sum over a rotated
        # array changes accumulation order, and its round-off could exceed
        # the sum bound.
        return (float(a.max()), float(a.sum(dtype=np.float64)))

    def _sorted(a):
        return np.sort(a.astype(np.float64).ravel())

    def _may_copy(s_a, s_b):
        return (abs(s_a[0] - s_b[0]) <= _E10_PREFILTER_MAX
                and abs(s_a[1] - s_b[1]) <= n_elem * _E10_PREFILTER_SUM)

    back_stats = {(rb, d): _stats(kernels[rb, d])
                  for rb in range(R) for d in range(1, D)}
    back_sorted = {}

    if n_front >= n_back:
        # The larger (or equal) block is the front one: crop and outside-mass
        # are hoisted per (r, k) and apply across every back r_b; then every
        # back node d >= 1 of every radial bin is compared against the crop.
        start = stop = None
        inside = None
        if n_front > n_back:
            start = (n_front - n_back) // 2
            stop = start + n_back
            inside = np.zeros((n_front, n_front), dtype=bool)
            inside[start:stop, start:stop] = True
        for r in range(R):
            for k in range(F):
                kf = kernels_front[r, k]
                if inside is not None:
                    if np.any(np.abs(kf[~inside]) > _E10_OUTSIDE_EPS):  # E10 step 1
                        continue  # mass outside the crop -> no pair at (r, k) is equal
                    crop = kf[start:stop, start:stop]
                else:
                    crop = kf
                s_crop = _stats(crop)
                crop_sorted = None
                for rb in range(R):
                    for d in range(1, D):
                        if not _may_copy(s_crop, back_stats[(rb, d)]):
                            continue
                        if crop_sorted is None:
                            crop_sorted = _sorted(crop)
                        bkey = (rb, d)
                        if bkey not in back_sorted:
                            back_sorted[bkey] = _sorted(kernels[rb, d])
                        if (np.max(np.abs(crop_sorted - back_sorted[bkey]))
                                > _E10_PREFILTER_SORTED):
                            continue
                        label = _e10_copy_label(crop, kernels[rb, d])
                        if label is not None:
                            _reject(r, k, rb, d, label)
    else:
        # The larger block is the back one: crop per (r_b, d) once; the
        # outside-mass continue applies for that (r_b, d) across every front
        # r. The smaller (front) block is compared in full.
        start = (n_back - n_front) // 2
        stop = start + n_front
        inside = np.zeros((n_back, n_back), dtype=bool)
        inside[start:stop, start:stop] = True
        front_stats = {(r, k): _stats(kernels_front[r, k])
                       for r in range(R) for k in range(F)}
        front_sorted = {}
        for rb in range(R):
            for d in range(1, D):
                kb = kernels[rb, d]
                if np.any(np.abs(kb[~inside]) > _E10_OUTSIDE_EPS):
                    continue
                crop = kb[start:stop, start:stop]
                s_crop = _stats(crop)
                crop_sorted = None
                for r in range(R):
                    for k in range(F):
                        fkey = (r, k)
                        if not _may_copy(s_crop, front_stats[fkey]):
                            continue
                        if crop_sorted is None:
                            crop_sorted = _sorted(crop)
                        if fkey not in front_sorted:
                            front_sorted[fkey] = _sorted(kernels_front[r, k])
                        if (np.max(np.abs(crop_sorted - front_sorted[fkey]))
                                > _E10_PREFILTER_SORTED):
                            continue
                        label = _e10_copy_label(crop, kernels_front[r, k])
                        if label is not None:
                            _reject(r, k, rb, d, label)


def front_labels_from_back_curve(object_distances_m, defocus_ratios,
                                 focus_distance_m, front_signed_diopters) -> np.ndarray:
    """Q2c-b front dmap labels: the back curve at the same |ΔD|.

    The back curve is ``(|ΔD|, defocus_ratio)`` over the back nodes in file
    order (the focus delta contributes (0, defocus_ratios[0]), so labels stay
    positive for small front offsets); values beyond the farthest back node
    are extended linearly on the last interval (and below the first,
    symmetrically). ``isclose``-identical |ΔD| therefore get identical labels
    on both sides of focus, which is what makes the identity snap symmetric.
    """
    od = np.asarray(object_distances_m, dtype=np.float64).ravel()
    ratios = np.asarray(defocus_ratios, dtype=np.float64).ravel()
    fd = np.asarray(front_signed_diopters, dtype=np.float64).ravel()
    if od.ndim != 1 or ratios.ndim != 1 or od.shape != ratios.shape or od.size < 3:
        raise ValueError("object_distances_m/defocus_ratios must be matching 1-D (>= 3 nodes)")
    focus = float(focus_distance_m)
    x = np.abs(1.0 / od - 1.0 / focus)  # file order: delta first -> x[0] == 0.0
    out = np.empty(fd.shape, dtype=np.float64)
    for j, q in enumerate(fd):
        if q <= x[0]:
            slope = (ratios[1] - ratios[0]) / (x[1] - x[0]) if x[1] > x[0] else 0.0
            out[j] = ratios[0] + (q - x[0]) * slope
        elif q >= x[-1]:
            slope = (ratios[-1] - ratios[-2]) / (x[-1] - x[-2]) if x[-1] > x[-2] else 0.0
            out[j] = ratios[-1] + (q - x[-1]) * slope
        else:
            out[j] = np.interp(q, x, ratios)
    return out


def validate_v2(npz) -> None:
    """Validate a schema-2.0 (layout L-sep) render tensor.

    numpy-only (plus stdlib ``hashlib``): usable by the builder, by
    ``summicron.render.convolve.load_tensor`` and copyable by the s34 fork.
    ``npz`` is an open ``NpzFile`` or a mapping key -> array (the caller
    opens the file; this module never reads from disk).
    Returns ``None``; raises ``ValueError`` naming the first failed rule.

    Covers every rule of the locked-spec-s35.md §2 table, the E10 byte-level
    non-copy check (§1), and every v1 rule on the v1 keys (mirroring
    ``load_tensor``'s v1 gate). The lens sha256 pins (G-B) are build gates,
    not loader rules: this only checks the stored sha256 strings against the
    raw stored bytes.
    """
    files, get = _npz_entries(npz)
    missing = [k for k in _V2_REQUIRED_KEYS if k not in files]
    if missing:
        raise ValueError(f"schema 2.0 tensor missing required keys: {missing}")

    sv_str = _ascii_scalar(get("schema_version"))
    if sv_str != SCHEMA_VERSION_V2:
        raise ValueError(f"schema_version must be {SCHEMA_VERSION_V2!r}; got {sv_str!r}")

    # §2 table: focus_index / front_kernel_box are int () scalars — checked
    # on the raw stored array before int() (a float 183.7 or the string "10"
    # must not truncate/parse their way past the value gates).
    fi = np.asarray(get("focus_index"))
    if fi.shape != () or fi.dtype.kind not in ("i", "u"):
        raise ValueError(
            f"focus_index must be a 0-d integer scalar; got dtype {fi.dtype} shape {fi.shape}")
    focus_index = int(fi.item())
    if focus_index != FOCUS_INDEX_V2:
        raise ValueError(f"focus_index must be {FOCUS_INDEX_V2}; got {focus_index}")

    # --- back block (v1 keys, v1 rules) ------------------------------------
    kraw = np.asarray(get("kernels"))
    if kraw.dtype != np.float32:
        raise ValueError(f"kernels must be float32; got dtype {kraw.dtype}")
    if kraw.ndim != 4:
        raise ValueError(f"kernels must be 4D (R, D, H, W); got shape {kraw.shape}")
    R, D, kH, kW = (int(x) for x in kraw.shape)
    if R < 1 or D < 1:
        raise ValueError(f"kernels has zero-size R or D axis: shape={kraw.shape}")
    if kH != kW:
        raise ValueError(f"kernels must be square; got (kH, kW)=({kH}, {kW})")
    if kH % 2 == 0:
        raise ValueError(f"kernels box must be odd (v2 is never an intermediate tensor); got {kH}")
    if D != N_BACK_V2:
        raise ValueError(f"schema 2.0 back block must have D = {N_BACK_V2}; got {D}")
    if not np.all(np.isfinite(kraw)):
        bad = tuple(int(x) for x in np.argwhere(~np.isfinite(kraw))[0])
        raise ValueError(f"kernels contains non-finite values (NaN/Inf); first at index {bad}")
    if np.any(kraw < _V2_MIN_VALUE):
        raise ValueError(
            f"kernels contains a value below -1e-6; PSFs must be non-negative. "
            f"min = {float(kraw.min())}"
        )

    # Audit round 1 (adversarial BUG 1): back d0 must BE a delta, not only
    # carry delta_guard_applied=True. The front pass hard-codes
    # conv._make_delta for its focus row while the back pass reads
    # kernels[:, 0], so a non-delta d0 would make the shared focus delta of
    # the signed view (spec §2, i == focus_index) differ across the focus
    # plane. v1 assemble_tensor forces these bytes, so real files pass.
    d0_exact = make_delta(kH).astype(np.float32)
    for r in range(R):
        if not np.array_equal(kraw[r, 0], d0_exact):
            raise ValueError(
                f"kernels[r={r}, d=0] is not the exact centred delta; the "
                f"schema 2.0 back d0 must equal make_delta({kH}) as float32 "
                f"(the shared focus delta of the signed view)"
            )

    # s37 A3 (E10-style): only a file that stores back_diopters (a v3 retrace) is held to the
    # re-use guard; v1/v2 files validate exactly as in 0.5.3.1. Every traced back node
    # (d >= 1, never the shared delta d0) must be its own trace: no exact copy of another
    # (r, d), in any of the 8 dihedral orientations (non-adjacent, cross-bin, mirrored).
    # An interpolated midpoint needs a residual threshold nobody has ruled (open item).
    if "back_diopters" in files and D > 2:
        seen: dict = {}
        for r in range(R):
            for d in range(1, D):
                a = kraw[r, d]
                digs = {hashlib.sha256(np.ascontiguousarray(np.rot90(t, k)).tobytes()).digest()
                        for t in (a, a.T) for k in range(4)}
                for dig in digs:
                    prev = seen.get(dig)
                    if prev is not None and prev != (r, d):
                        raise ValueError(
                            f"kernels back nodes (r={r}, d={d}) and (r={prev[0]}, d={prev[1]}) "
                            f"are byte-equal copies (up to rotation or mirror); "
                            f"every traced back node must be its own trace"
                        )
                for dig in digs:
                    seen[dig] = (r, d)

    radial_edges = np.asarray(get("radial_edges"), dtype=np.float64)
    if radial_edges.shape != (R + 1,):
        raise ValueError(f"radial_edges length {radial_edges.shape} != R+1 = {R + 1}")
    if not np.all(np.isfinite(radial_edges)):
        raise ValueError("radial_edges contains non-finite values")
    if not np.all(np.diff(radial_edges) > 0):
        raise ValueError("radial_edges must be strictly increasing")

    defocus_ratios = np.asarray(get("defocus_ratios"), dtype=np.float64)
    if defocus_ratios.shape != (D,):
        raise ValueError(f"defocus_ratios length {defocus_ratios.shape} != D = {D}")
    if not np.all(np.isfinite(defocus_ratios)):
        raise ValueError("defocus_ratios contains non-finite values")
    if not np.all(np.diff(defocus_ratios) > 0):
        raise ValueError("defocus_ratios must be strictly increasing")

    object_distances_m = np.asarray(get("object_distances_m"), dtype=np.float64)
    if object_distances_m.shape != (D,):
        raise ValueError(f"object_distances_m length {object_distances_m.shape} != D = {D}")
    if not np.all(np.isfinite(object_distances_m)):
        raise ValueError("object_distances_m contains non-finite values")
    if not np.all(object_distances_m > 0):
        raise ValueError("object_distances_m must be strictly positive (meters)")
    if not np.all(np.diff(object_distances_m) > 0):
        raise ValueError("object_distances_m must be monotonically increasing")

    focus_raw = np.asarray(get("focus_distance_m"))
    if focus_raw.shape != ():
        raise ValueError(f"focus_distance_m must be a scalar; got shape {focus_raw.shape}")
    focus = float(focus_raw)
    if not (np.isfinite(focus) and focus > 0):
        raise ValueError(f"focus_distance_m must be positive finite; got {focus}")

    # s37 A3: a v3 file (retraced back grid) stores back_diopters, the 10
    # traced back nodes in diopters behind the focus (no leading 0). v1/v2
    # files do not carry the key and are accepted as before.
    if "back_diopters" in files:
        bd = np.asarray(get("back_diopters"), dtype=np.float64)
        if bd.shape != (D - 1,):
            raise ValueError(f"back_diopters length {bd.shape} != D - 1 = {(D - 1,)}")
        if not np.all(np.isfinite(bd)):
            raise ValueError("back_diopters contains non-finite values")
        if not np.all(np.diff(bd) > 0):
            raise ValueError("back_diopters must be strictly increasing")
        if bd[0] <= 0:
            raise ValueError("back_diopters must not start at 0 (the focus delta is implicit)")
        bd_expected = 1.0 / object_distances_m[0] - 1.0 / object_distances_m[1:]
        if not np.allclose(bd, bd_expected, rtol=0.0, atol=_V2_DIOPTER_TOL):
            raise ValueError(
                "back_diopters inconsistent with object_distances_m "
                "(must equal 1/od[0] - 1/od[1:] to 1e-9 D)"
            )
    if not np.isclose(object_distances_m[0], focus, rtol=1e-6, atol=0.0):
        raise ValueError(
            f"object_distances_m[0]={object_distances_m[0]} != focus_distance_m={focus} (rel_tol=1e-6)"
        )
    if not bool(np.asarray(get("delta_guard_applied")).item()):
        raise ValueError("delta_guard_applied must be True in schema 2.0")
    if "corpus_ref_long_edge" in files:
        corpus_raw = np.asarray(get("corpus_ref_long_edge")).item()
        try:
            corpus = int(corpus_raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"corpus_ref_long_edge must be an integer; got {corpus_raw!r}") from exc
        if corpus <= 0:
            raise ValueError(f"corpus_ref_long_edge must be positive; got {corpus}")

    # --- front block (§2 table) ---------------------------------------------
    # Every dtype is checked on the RAW stored array before any conversion
    # (review-A1 fix 2: a table-pinned f64 / <U64 dtype may not be coerced).
    fd = np.asarray(get("front_signed_diopters"))
    if fd.ndim != 1 or fd.size < 1:
        raise ValueError(f"front_signed_diopters must be a non-empty 1-D array; got shape {fd.shape}")
    if fd.dtype != np.float64:
        raise ValueError(f"front_signed_diopters must be float64 (F,); got dtype {fd.dtype}")
    F = int(fd.size)
    if not np.all(np.isfinite(fd)):
        raise ValueError("front_signed_diopters contains non-finite values")
    if not np.all(fd > 0):
        raise ValueError("front_signed_diopters must be strictly positive (front is positive, E1)")
    if not np.all(np.diff(fd) > 0):
        raise ValueError("front_signed_diopters must be strictly ascending (ordered by increasing ΔD)")

    front_od = np.asarray(get("front_object_distances_m"))
    if front_od.dtype != np.float64:
        raise ValueError(f"front_object_distances_m must be float64 (F,); got dtype {front_od.dtype}")
    if front_od.shape != (F,):
        raise ValueError(f"front_object_distances_m length {front_od.shape} != F = {F}")
    if not np.all(np.isfinite(front_od)):
        raise ValueError("front_object_distances_m contains non-finite values")
    if not np.all(front_od > 0):
        raise ValueError("front_object_distances_m must be strictly positive (meters)")
    if not np.all(np.diff(front_od) < 0):
        raise ValueError("front_object_distances_m must be strictly decreasing (nearer than the focus)")
    if not np.allclose(1.0 / front_od - 1.0 / focus, fd, rtol=0.0, atol=_V2_DIOPTER_TOL):
        raise ValueError(
            "front_object_distances_m inconsistent with front_signed_diopters "
            "(1/od - 1/focus_distance_m must match the ΔD list to 1e-9 D)"
        )

    front_ratios = np.asarray(get("front_defocus_ratios"))
    if front_ratios.dtype != np.float64:
        raise ValueError(f"front_defocus_ratios must be float64 (F,); got dtype {front_ratios.dtype}")
    if front_ratios.shape != (F,):
        raise ValueError(f"front_defocus_ratios length {front_ratios.shape} != F = {F}")
    if not np.all(np.isfinite(front_ratios)):
        raise ValueError("front_defocus_ratios contains non-finite values")
    if not np.all(front_ratios > 0):
        raise ValueError("front_defocus_ratios must be strictly positive")
    if not np.all(np.diff(front_ratios) > 0):
        raise ValueError("front_defocus_ratios must be strictly ascending")
    # Q2c-b value rule: the back curve at the same |ΔD| (review-A1 fix 2).
    q2c_labels = front_labels_from_back_curve(
        object_distances_m, defocus_ratios, focus, fd)
    if not np.allclose(front_ratios, q2c_labels, rtol=0.0, atol=_V2_Q2C_LABEL_TOL):
        bad = int(np.argmax(~np.isclose(front_ratios, q2c_labels, rtol=0.0,
                                        atol=_V2_Q2C_LABEL_TOL)))
        raise ValueError(
            f"front_defocus_ratios[{bad}] = {float(front_ratios[bad])} != the Q2c-b "
            f"back-curve label {float(q2c_labels[bad])} (front_labels_from_back_curve, "
            f"absolute tolerance {_V2_Q2C_LABEL_TOL})"
        )

    fb = np.asarray(get("front_build"))
    # §2 table pins ``<U…``; bytes (``S``) storage is rejected, as the sha
    # pins reject anything but <U64 below.
    if fb.shape != () or fb.dtype.kind != "U":
        raise ValueError(
            f"front_build must be a 0-d <U string scalar; got dtype {fb.dtype} shape {fb.shape}")
    fb_str = _ascii_scalar(fb)
    if not fb_str.strip():
        raise ValueError(
            "front_build must be a non-empty provenance string (optiland version, "
            "seed, rays_grid and the builder git sha; §2 table)")
    if not fb_str.isascii():
        raise ValueError(
            "front_build must be ASCII (a fullwidth '/' or backslash can hide a path)")
    for tok in _FRONT_BUILD_FORBIDDEN:
        if tok in fb_str:
            raise ValueError(
                f"front_build must contain no filesystem path (the release privacy "
                f"scan reads npz strings); found {tok!r} in {fb_str!r}"
            )

    kfraw = np.asarray(get("kernels_front"))
    if kfraw.dtype != np.float32:
        raise ValueError(f"kernels_front must be float32; got dtype {kfraw.dtype}")
    if kfraw.ndim != 4:
        raise ValueError(f"kernels_front must be 4D (R, F, Hf, Hf); got shape {kfraw.shape}")
    fR, fF, Hf, Wf = (int(x) for x in kfraw.shape)
    if fR != R:
        raise ValueError(f"kernels_front radial axis {fR} != R = {R} (from kernels)")
    if fF != F:
        raise ValueError(f"kernels_front node axis {fF} != F = {F} (from front_signed_diopters)")
    if Hf != Wf:
        raise ValueError(f"kernels_front must be square; got (Hf, Wf)=({Hf}, {Wf})")
    if Hf % 2 == 0:
        raise ValueError(f"front kernel box must be odd; got {Hf}")
    if Hf < MIN_FRONT_BOX_V2:
        raise ValueError(
            f"front kernel box {Hf} is below the minimum {MIN_FRONT_BOX_V2} (E10 sizes the box to the PSF)"
        )
    box_arr = np.asarray(get("front_kernel_box"))
    if box_arr.shape != () or box_arr.dtype.kind not in ("i", "u"):
        raise ValueError(
            f"front_kernel_box must be a 0-d integer scalar; got dtype {box_arr.dtype} shape {box_arr.shape}")
    box = int(box_arr.item())
    if box != Hf:
        raise ValueError(f"front_kernel_box {box} != kernels_front size {Hf}")
    if not np.all(np.isfinite(kfraw)):
        bad = tuple(int(x) for x in np.argwhere(~np.isfinite(kfraw))[0])
        raise ValueError(f"kernels_front contains non-finite values (NaN/Inf); first at index {bad}")
    if np.any(kfraw < _V2_MIN_VALUE):
        raise ValueError(
            f"kernels_front contains a value below -1e-6; PSFs must be non-negative. "
            f"min = {float(kfraw.min())}"
        )
    delta32 = make_delta(Hf).astype(np.float32)
    for r in range(R):
        for k in range(F):
            if np.array_equal(kfraw[r, k], delta32):
                raise ValueError(
                    f"kernels_front[r={r}, k={k}] is an exact delta; the front block "
                    f"must hold traced nodes only"
                )
    sums = np.abs(kfraw).sum(axis=(2, 3), dtype=np.float64)  # L1 is the abs-sum
    if not np.all(np.abs(sums - 1.0) <= _V2_L1_TOL):
        r_, k_ = np.argwhere(~(np.abs(sums - 1.0) <= _V2_L1_TOL))[0]
        raise ValueError(
            f"kernels_front[r={int(r_)}, k={int(k_)}] L1 = {float(sums[r_, k_])} != 1 "
            f"(tolerance {_V2_L1_TOL})"
        )
    for key in ("front_transmission", "front_transmission_nominal_disc", "front_pixel_pitch_um"):
        arr = np.asarray(get(key))  # required key (§2 table); dtype on the raw array
        if arr.dtype != np.float64:
            raise ValueError(f"{key} must be float64 (R, F); got dtype {arr.dtype}")
        if arr.shape != (R, F):
            raise ValueError(f"{key} shape {arr.shape} != (R, F) = {(R, F)}")
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"{key} contains non-finite values")

    # --- signed view ---------------------------------------------------------
    sd = np.asarray(get("signed_diopters"))
    if sd.dtype != np.float64:
        raise ValueError(f"signed_diopters must be float64 (D + F,); got dtype {sd.dtype}")
    if sd.shape != (D + F,):
        raise ValueError(
            f"signed_diopters length {sd.shape} != D + F = {(D + F,)} (11 back + {F} front nodes)"
        )
    if not np.all(np.isfinite(sd)):
        raise ValueError("signed_diopters contains non-finite values")
    if not np.all(np.diff(sd) > 0):
        raise ValueError("signed_diopters must be strictly ascending")
    if sd[focus_index] != 0.0:
        raise ValueError(
            f"signed_diopters[focus_index] must be exactly 0.0 (the shared focus delta); got {sd[focus_index]}"
        )
    expected = np.empty(D + F, dtype=np.float64)
    expected[:focus_index] = 1.0 / object_distances_m[focus_index:0:-1] - 1.0 / focus
    expected[focus_index] = 0.0
    expected[focus_index + 1:] = fd
    if not np.allclose(sd, expected, rtol=0.0, atol=_V2_DIOPTER_TOL):
        raise ValueError(
            "signed_diopters inconsistent with the two blocks (head must equal the back "
            "nodes' 1/od - 1/focus, tail must equal front_signed_diopters)"
        )

    # --- E10 non-copy, then the internal sha256 pins -------------------------
    _e10_non_copy_check(kraw, kfraw)
    for key in ("kernels_sha256", "kernels_front_sha256"):
        stored = np.asarray(get(key))
        if stored.shape != () or stored.dtype != np.dtype("<U64"):
            raise ValueError(
                f"{key} must be a <U64 scalar sha256 hex string; "
                f"got dtype {stored.dtype} shape {stored.shape}")
    if array_sha256(kraw) != _ascii_scalar(get("kernels_sha256")):
        raise ValueError("kernels_sha256 does not match the stored kernels bytes")
    if array_sha256(kfraw) != _ascii_scalar(get("kernels_front_sha256")):
        raise ValueError("kernels_front_sha256 does not match the stored kernels_front bytes")


def signed_view(t: dict) -> list[np.ndarray]:
    """The signed index map of a schema-2.0 ``load_tensor`` dict (spec §2).

    Element ``i`` (0-based) is the ``(R, H, W)`` kernel slab at signed index
    ``i``: ``i < focus_index`` -> ``kernels[:, focus_index - i]`` (far ...
    near back nodes), ``i == focus_index`` -> ``kernels[:, 0]`` (the shared
    focus delta), ``i > focus_index`` -> ``kernels_front[:, i - focus_index
    - 1]`` (near the focus ... nearest object). The two blocks keep their
    own boxes, so the result is a list, never a concatenated spatial array.
    """
    front = t.get("front")
    if front is None:
        raise ValueError("signed_view needs a schema 2.0 tensor dict (no 'front' block)")
    signed = t.get("signed")
    if signed is None:
        raise ValueError("signed_view needs a schema 2.0 tensor dict (no 'signed' block)")
    kernels = np.asarray(t["kernels"])
    kernels_front = np.asarray(front["kernels"])
    focus_index = int(signed["focus_index"])
    D, F = int(kernels.shape[1]), int(kernels_front.shape[1])
    if focus_index != D - 1:
        raise ValueError(f"focus_index {focus_index} != D - 1 = {D - 1}")
    if np.asarray(signed["signed_diopters"]).shape != (D + F,):
        raise ValueError(
            f"signed_diopters length {np.asarray(signed['signed_diopters']).shape} != D + F = {(D + F,)}"
        )
    return [
        kernels[:, D - 1 - i] if i < focus_index
        else (kernels[:, 0] if i == focus_index else kernels_front[:, i - focus_index - 1])
        for i in range(D + F)
    ]


def assemble_front_block(tensor_dict, kernels_front, front_signed_diopters, *,
                         front_defocus_ratios=None, front_object_distances_m=None,
                         front_transmission=None, front_transmission_nominal_disc=None,
                         front_pixel_pitch_um=None, front_build=None) -> dict:
    """The v2 sibling of :func:`assemble_tensor` (layout L-sep, spec §2).

    ``tensor_dict`` is the output of :func:`assemble_tensor` (the back block,
    byte-identical to v1). Returns a NEW npz-ready dict: the v1 keys
    unchanged, ``schema_version`` set to ``"2.0"``, plus the front block and
    the signed-view keys. Forces no delta in the front block and
    L1-normalises every ``(r, k)`` front kernel. Defaults:
    ``front_object_distances_m`` = ``1/(1/focus + ΔD)`` (entrance-pupil
    datum, as ``set_object``); ``front_defocus_ratios`` = the Q2c-b labels
    from :func:`front_labels_from_back_curve`. The three
    ``front_transmission*`` arrays and ``front_build`` are required (§2
    table). ``assemble_tensor`` (v1) is unchanged.
    """
    out = dict(tensor_dict)
    for need in ("kernels", "object_distances_m", "defocus_ratios", "focus_distance_m"):
        if need not in out:
            raise ValueError(f"assemble_front_block needs the assemble_tensor output (missing {need!r})")
    focus = float(np.asarray(out["focus_distance_m"]).item())
    k32 = np.asarray(out["kernels"], dtype=np.float32)
    if k32.ndim != 4:
        raise ValueError(f"back kernels must be 4D; got shape {k32.shape}")
    R, D = int(k32.shape[0]), int(k32.shape[1])
    if D != N_BACK_V2:
        raise ValueError(
            f"assemble_front_block expects {N_BACK_V2} back nodes (focus_index {FOCUS_INDEX_V2}); got D={D}"
        )

    fd = np.asarray(front_signed_diopters, dtype=np.float64).ravel()
    if fd.size < 1:
        raise ValueError("front_signed_diopters must have at least one node")
    if not (np.all(np.isfinite(fd)) and np.all(fd > 0) and np.all(np.diff(fd) > 0)):
        raise ValueError("front_signed_diopters must be finite, positive and strictly ascending")
    F = int(fd.size)

    kf = np.asarray(kernels_front, dtype=np.float64)
    if kf.ndim != 4:
        raise ValueError(f"kernels_front must be 4D (R, F, Hf, Hf); got shape {kf.shape}")
    if kf.shape[0] != R or kf.shape[1] != F:
        raise ValueError(f"kernels_front shape {kf.shape} != ({R}, {F}, Hf, Hf)")
    if kf.shape[2] != kf.shape[3]:
        raise ValueError(f"front kernels must be square; got {kf.shape[2:]}")
    Hf = int(kf.shape[2])
    if Hf % 2 == 0:
        raise ValueError(f"front kernel box must be odd; got {Hf}")
    if Hf < MIN_FRONT_BOX_V2:
        raise ValueError(f"front kernel box {Hf} is below the minimum {MIN_FRONT_BOX_V2} (E10)")
    if not np.all(np.isfinite(kf)):
        raise ValueError("kernels_front contains non-finite values")
    if np.any(kf < 0):
        raise ValueError("kernels_front contains negative values")
    sums = kf.sum(axis=(2, 3))
    if not np.all(sums > 0):
        r_, k_ = np.argwhere(~(sums > 0))[0]
        raise ValueError(
            f"front kernel (r={int(r_)}, k={int(k_)}) has no energy (all zero); cannot L1-normalise"
        )
    kf32 = np.ascontiguousarray((kf / sums[..., None, None]).astype(np.float32))
    delta32 = make_delta(Hf).astype(np.float32)
    for r in range(R):
        for k in range(F):
            if np.array_equal(kf32[r, k], delta32):
                raise ValueError(
                    f"front kernel (r={r}, k={k}) is an exact delta; the front block "
                    f"must hold traced nodes only"
                )

    od = np.asarray(out["object_distances_m"], dtype=np.float64)
    if front_object_distances_m is None:
        front_od = 1.0 / (1.0 / focus + fd)
    else:
        front_od = np.asarray(front_object_distances_m, dtype=np.float64).ravel()
        if front_od.shape != fd.shape:
            raise ValueError(f"front_object_distances_m length {front_od.shape} != F = {F}")
        if not (np.all(np.isfinite(front_od)) and np.all(front_od > 0) and np.all(np.diff(front_od) < 0)):
            raise ValueError("front_object_distances_m must be finite, positive and strictly decreasing")
        if not np.allclose(1.0 / front_od - 1.0 / focus, fd, rtol=0.0, atol=_V2_DIOPTER_TOL):
            raise ValueError(
                "front_object_distances_m inconsistent with front_signed_diopters "
                "(must match 1/(1/focus + ΔD) to 1e-9 D)"
            )

    if front_defocus_ratios is None:
        front_ratios = front_labels_from_back_curve(
            od, np.asarray(out["defocus_ratios"], dtype=np.float64), focus, fd
        )
    else:
        front_ratios = np.asarray(front_defocus_ratios, dtype=np.float64).ravel()
        if front_ratios.shape != fd.shape:
            raise ValueError(f"front_defocus_ratios length {front_ratios.shape} != F = {F}")
        if not (np.all(np.isfinite(front_ratios)) and np.all(front_ratios > 0)
                and np.all(np.diff(front_ratios) > 0)):
            raise ValueError("front_defocus_ratios must be finite, positive and strictly ascending")

    signed_diopters = np.concatenate(
        [1.0 / od[1:][::-1] - 1.0 / focus, np.zeros(1, dtype=np.float64), fd]
    )

    out["schema_version"] = np.array(SCHEMA_VERSION_V2)
    out["kernels_front"] = kf32
    out["front_signed_diopters"] = fd
    out["front_object_distances_m"] = front_od
    out["front_defocus_ratios"] = front_ratios
    out["front_kernel_box"] = np.int64(Hf)
    out["signed_diopters"] = signed_diopters
    out["focus_index"] = np.int64(FOCUS_INDEX_V2)
    out["kernels_sha256"] = np.array(array_sha256(k32))
    out["kernels_front_sha256"] = np.array(array_sha256(kf32))
    # The §2 table makes the three front_transmission* arrays and front_build
    # part of the schema; validate_v2 requires them, so the producer side
    # refuses to write a tensor the loader would reject (review-A1 fix 2).
    for key, value in (
        ("front_transmission", front_transmission),
        ("front_transmission_nominal_disc", front_transmission_nominal_disc),
        ("front_pixel_pitch_um", front_pixel_pitch_um),
    ):
        if value is None:
            raise ValueError(f"{key} is required in schema 2.0 (locked-spec-s35.md §2 table)")
        arr = np.asarray(value, dtype=np.float64)
        if arr.shape != (R, F):
            raise ValueError(f"{key} shape {arr.shape} != (R, F) = {(R, F)}")
        out[key] = arr
    if front_build is None:
        raise ValueError("front_build is required in schema 2.0 (locked-spec-s35.md §2 table)")
    out["front_build"] = np.asarray(front_build)
    return out
