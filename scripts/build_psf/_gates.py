"""Pure (numpy-only) helpers for the PSF tensor build gates. No optiland import."""
from __future__ import annotations

import numpy as np

G_S_TOL = 0.03          # traced 99.9th-pct disc vs real-ray meridional-scan disc


def ref3_diameter_um(delta_mm: float, xpd_mm: float, xpl_mm: float) -> float:
    """Paraxial (no spherical aberration) full blur diameter, in um, at a sensor plane
    displaced ``delta_mm`` from the paraxial image: the exit-pupil cone converges to the
    paraxial image at distance |XPL|, so radius = delta * (XPD/2) / |XPL| (NOT the
    exit-pupil-to-sensor distance, which under-reads by |XPL|/(|XPL|+delta))."""
    return 1e3 * abs(delta_mm) * xpd_mm / abs(xpl_mm)


def gs_ratio_ok(traced_um: float, marginal_um: float, tol: float = G_S_TOL) -> bool:
    """G-S: the traced disc must match the independent real-ray meridional-scan disc (includes the stop-edge marginal ray) within tol."""
    return bool(marginal_um > 0 and abs(traced_um / marginal_um - 1.0) <= tol)


def t_scale(h1_nominal_mm: float, epd_collimated_mm: float) -> float:
    """Factor turning T (passing / nominal launch disc) into passing / real collimated-EPD
    area. h1_nominal_mm = surface-1 height of the nominal launch-disc edge ray."""
    return (h1_nominal_mm / (0.5 * epd_collimated_mm)) ** 2


# ------------------------------------------------------------------ s35 front (work package A2)
# Pure numpy-only helpers for the signed front-of-focus build gates
# (locked-spec-s35.md §1 E9/E10, §2 Builder). No optiland import anywhere in
# this module: tests/unit/test_s35_build_front_helpers.py imports it in the
# isummicron env, where optiland is not installed.

FRONT_MIN_BOX = 183        # E10: the front box is sized to the PSF, floored at the v1 box
FRONT_GZ_TOL_M = 1e-9      # G-Z: object-distance agreement, in metres
G_X_M_DEFAULT = 3.0        # E10 G-X multiple m (proposed 3; measured in the A2 smoke)


def front_rng_key(seed: int, r: int, delta_d: float) -> list:
    """Ray-jitter key of a front node (E9): ``[seed, r, 1, round(delta_d*1e6)]``.

    The key comes from the ΔD value, not from the list position, and is
    disjoint from the back key ``[seed, r, d]`` (four entries, never a back key).
    """
    return [int(seed), int(r), 1, int(round(float(delta_d) * 1e6))]


def front_cache_name(r: int, k: int) -> str:
    """Ray-cache node name of a front node (E9): ``r{r:02d}_f{k:02d}``."""
    return f"r{int(r):02d}_f{int(k):02d}"


def front_box_size(h995_px: float) -> int:
    """E10 builder rule for the starting front box: ``max(183, 2*(ceil(h99.5)+3)+1)``.

    Always odd; the builder's +20 ring-growth loop applies on top. ``h995_px``
    is the 99.5th-percentile Chebyshev half-extent, in pixels at 5712.
    """
    h = float(h995_px)
    if not (np.isfinite(h) and h >= 0.0):
        raise ValueError(f"h995_px must be finite and >= 0; got {h}")
    box = 2 * (int(np.ceil(h)) + 3) + 1
    return max(FRONT_MIN_BOX, int(box))


def gs_rows(F: int) -> list:
    """The 1-based front G-S rows ``{1, 3, 5, F}`` that exist, deduplicated, ascending."""
    F = int(F)
    if F < 1:
        raise ValueError(f"F must be >= 1; got {F}")
    return sorted({k for k in (1, 3, 5, F) if 1 <= k <= F})


def gs_binding_rows(F: int) -> list:
    """The binding front G-S rows (§2 Builder): for F >= 3 every existing row
    except f1 binds (as v1 binds d3/d5/d10 and leaves d1 report-only); for
    F < 3 every existing row binds (the A2 smoke has F = 2: f1 and f2 bind)."""
    rows = gs_rows(F)
    if int(F) >= 3:
        return [k for k in rows if k != 1]
    return rows


def gp_parity_ok(parity: float, front: bool) -> bool:
    """G-P (binding on axis): front-node pupil parity must be negative,
    back-node (d >= 1) parity positive. Zero or non-finite never passes."""
    p = float(parity)
    if not np.isfinite(p) or p == 0.0:
        return False
    return bool(p < 0.0) if bool(front) else bool(p > 0.0)


def gz_distance_ok(od_m: float, focus_m: float, delta_d: float) -> bool:
    """G-Z: the object distance read back from the traced optic must be nearer
    than the focus (``od < focus``) and match ``1/(1/focus + delta_d)`` to 1e-9 m."""
    od, f, dd = float(od_m), float(focus_m), float(delta_d)
    if not (np.isfinite(od) and np.isfinite(f) and np.isfinite(dd)):
        return False
    if f <= 0.0 or dd <= 0.0 or od <= 0.0:
        return False
    if not od < f:
        return False
    return bool(abs(od - 1.0 / (1.0 / f + dd)) <= FRONT_GZ_TOL_M)


def rel_l2(a, b) -> float:
    """Relative L2 distance ``||a-b|| / ||a||`` (0 when both arrays are zero)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    na = float(np.linalg.norm(a))
    if na == 0.0:
        return 0.0 if float(np.linalg.norm(b)) == 0.0 else float("inf")
    return float(np.linalg.norm(a - b) / na)


def gx_distinct_ok(rel_l2_min: float, split_half_l2: float, m: float) -> bool:
    """G-X (E10): the front/back rel L2 minimum (over all back nodes and the
    four orientations, at the G-N 2048 scale) must exceed ``m`` times the
    node's own G-N split-half rel L2 (strictly)."""
    return bool(float(rel_l2_min) > float(m) * float(split_half_l2))


def rim_ratio(kernel, r_outer_lo: float = 0.8, r_outer_hi: float = 0.97,
              r_core: float = 0.5) -> float:
    """E10 rim ratio (report-only, on axis): kernel mass in the outer ring
    ``r_outer_lo..r_outer_hi`` times the half box, divided by the mass inside
    ``r_core`` times the half box. > 1 rim-bright (soap bubble), < 1
    centre-bright with a halo (research-A §4.2). ``inf`` when the core is empty
    and the ring carries mass, ``nan`` when the kernel is empty entirely."""
    k = np.asarray(kernel, dtype=np.float64)
    if k.ndim != 2 or k.shape[0] != k.shape[1]:
        raise ValueError(f"kernel must be a square 2-D array; got shape {k.shape}")
    n = int(k.shape[0])
    if n % 2 == 0:
        raise ValueError(f"kernel box must be odd; got {n}")
    c = n // 2
    yy, xx = np.indices((n, n), dtype=np.float64)
    rr = np.hypot(yy - c, xx - c) / c
    ring = float(k[(rr >= r_outer_lo) & (rr <= r_outer_hi)].sum())
    core = float(k[rr < r_core].sum())
    if core <= 0.0:
        return float("inf") if ring > 0.0 else float("nan")
    return float(ring / core)
