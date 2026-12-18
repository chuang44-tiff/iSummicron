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


# --------------------------------------------------------------------------- s37 back retrace (A1)
N_BACK_NODES = 10          # traced back nodes (schema D = 11 = focus delta + 10)

# sha256 of ``kernels[:, -1]`` (float32, C-contiguous ``.tobytes()``, shape (12, K, K)) of the
# 0.5.3 shipped files (summicron/_artifacts, schema 2.0; identical in the frozen v2 copies).
# Provenance: computed from the shipped tensors at base 3bf0b0b (0.5.3.1); the far node is the
# 20 m trace, which a custom --back-diopters list ending in ``cap`` must reproduce byte for byte.
FAR_NODE_SHA256 = {
    "35": "fc1bdd3529f1b58c534adee6caeca69bacfdde0cbcfe1b87b43b8db62b5f6e3e",
    "50": "6ff2f8b524c387efb82fa1d1c8152c1cddb5a61b7f0f3e1c837d39d58f6c1a98",
}
# sha256 of ``kernels[:, 0]``: the S2 strict delta (identical for both lenses).
D0_DELTA_SHA256 = "8254e1135c9d8936eae684635b428da322766172ad3f87d70046a3849ee1b6ea"


def parse_back_diopters(text, focus_m: float, far_m: float, n: int = N_BACK_NODES) -> list:
    """Parse ``--back-diopters`` into ``n`` entries (floats, last the string ``"cap"``).

    ``cap`` is the 20 m far end, ``1/focus - 1/far``. Every malformed list raises
    ``SystemExit("FAIL: ...")``; ``text`` must already be tested with ``is not None``.
    """
    if text is None or not str(text).strip():
        raise SystemExit("FAIL: --back-diopters is empty; expected a comma list of "
                         f"{n} strictly increasing diopters ending in 'cap'")
    toks = [t.strip() for t in str(text).split(",")]
    if any(t == "" for t in toks):
        raise SystemExit(f"FAIL: --back-diopters has an empty entry in {ascii(text)}")
    if len(toks) != n:
        raise SystemExit(f"FAIL: --back-diopters must give {n} nodes; got {len(toks)} in {ascii(text)}")
    cap_idx = [i for i, t in enumerate(toks) if t.lower() == "cap"]
    if any(toks[i] != "cap" for i in cap_idx):
        raise SystemExit("FAIL: --back-diopters token 'cap' must be lower case")
    if len(cap_idx) > 1:
        raise SystemExit("FAIL: --back-diopters 'cap' may appear only once")
    if cap_idx != [n - 1]:
        raise SystemExit("FAIL: --back-diopters must end with 'cap' (the 20 m far end), and 'cap' "
                         "may appear nowhere else")
    out: list = []
    for t in toks[:-1]:
        try:
            v = float(t)
        except ValueError:
            raise SystemExit(f"FAIL: --back-diopters entry {ascii(t)} is not a float") from None
        if not np.isfinite(v):
            raise SystemExit(f"FAIL: --back-diopters entry {ascii(t)} is not finite")
        out.append(v)
    limit = 1.0 / float(focus_m)
    cap_d = limit - 1.0 / float(far_m)
    for v in out:
        if v <= 0.0:
            raise SystemExit(f"FAIL: --back-diopters entry {v} must be > 0 (behind the focus)")
        if v >= limit:
            raise SystemExit(f"FAIL: --back-diopters entry {v} must be < 1/focus = {limit:.6f} D")
    num = out + [cap_d]
    if any(b <= a for a, b in zip(num, num[1:])):
        raise SystemExit(f"FAIL: --back-diopters must be strictly increasing (cap = {cap_d:.6f} D); "
                         f"got {ascii(text)}")
    od = back_axes_from_diopters(out + ["cap"], focus_m, far_m)
    if not (np.all(np.isfinite(od)) and np.all(np.diff(od) > 0) and od[1] > float(focus_m)):
        raise SystemExit("FAIL: --back-diopters give object distances that are not finite and "
                         f"strictly increasing from the focus; got {ascii(text)}")
    return out + ["cap"]


def back_axes_from_diopters(back_d, focus_m: float = 0.7, far_m: float = 20.0):
    """Back object distances ``[focus] + 1/(1/focus - dD)``; the token ``cap`` maps to exactly
    ``far_m`` (1/(1/0.7 - 1.3785714285714286) is 19.999999999999982, so it is assigned, not computed)."""
    out = [float(focus_m)]
    for dd in back_d:
        if isinstance(dd, str):
            if dd != "cap":
                raise SystemExit(f"FAIL: back diopter token {dd!r} is not 'cap'")
            out.append(float(far_m))
        else:
            if not dd < 1.0 / focus_m:
                raise SystemExit(f"FAIL: back diopter {dd} is not behind the focus (< {1.0 / focus_m:.6f} D)")
            out.append(1.0 / (1.0 / focus_m - float(dd)))
    return np.asarray(out, dtype=np.float64)


def gb_status(custom_list, sha_ok: bool, pin_list):
    """G-B tri-state. No custom list: ``bool(sha_ok)`` (today's byte pin). A custom list
    (numeric diopters) gives ``"N/A"`` unless the pinned shipped file stores a ``back_diopters``
    list equal to it (rel 1e-12), in which case it is the real ``sha_ok`` comparison."""
    if custom_list is None:
        return bool(sha_ok)
    if pin_list is not None:
        a = np.asarray(custom_list, dtype=np.float64)
        b = np.asarray(pin_list, dtype=np.float64)
        if a.shape == b.shape and np.allclose(a, b, rtol=1e-12, atol=0.0):
            return bool(sha_ok)
    return "N/A"


def gates_pass(gates: dict) -> bool:
    """Exit rule: every gate true; ``"N/A"`` entries are excluded and never count as PASS."""
    for v in gates.values():
        if isinstance(v, str):
            if v == "N/A":
                continue
            return False          # fail closed: any other string is not a pass
        if not v:
            return False
    return True


def gate_label(v) -> str:
    if isinstance(v, str):
        return "N/A" if v == "N/A" else "FAIL"      # only the exact 'N/A' is not a failure
    return "PASS" if v else "FAIL"


def gb_far_ok(far_sha: str, d0_sha: str, lens_key: str) -> bool:
    """G-B-FAR on precomputed hex digests (this module stays numpy-only; the caller hashes):
    ``far_sha`` = sha256 of float32 ``kernels[:, -1]`` must equal the 0.5.3 far sha of the lens, and
    ``d0_sha`` = sha256 of ``kernels[:, 0]`` must be the strict S2 delta sha (``8254e113...``)."""
    return str(far_sha) == FAR_NODE_SHA256[str(lens_key)] and str(d0_sha) == D0_DELTA_SHA256


def gb_front_ok(front_sha: str, lens_key: str, pins: dict) -> bool:
    """G-B-FRONT: ``kernels_front_sha256`` equals ``KERNELS_FRONT_SHA256[lens]`` (``pins`` AST-read
    by the build script from ``summicron/render/_artifacts.py``)."""
    return str(front_sha) == str(pins[str(lens_key)])


def assemble_gb_gates(custom_list, sha_ok: bool, pin_list, far_sha: str, d0_sha: str,
                      front_sha: str, lens_key: str, front_pins: dict) -> dict:
    """The G-B family as one pure dict (the build does ``gates.update`` of it).

    ``G-B`` is :func:`gb_status` (tri-state: ``"N/A"`` for a custom back list with no pinned
    twin, never a PASS). Only a custom list adds ``G-B-FAR`` (far node + strict S2 delta) and
    ``G-B-FRONT`` (``kernels_front_sha256`` pin), both plain bools."""
    out = {"G-B": gb_status(custom_list, sha_ok, pin_list)}
    if custom_list is not None:
        out["G-B-FAR"] = bool(gb_far_ok(far_sha, d0_sha, lens_key))
        out["G-B-FRONT"] = bool(gb_front_ok(front_sha, lens_key, front_pins))
    return out


def back_cache_context(od_m, seed: int, grid: int, lens: str) -> dict:
    """Context stored in the back ray cache ``stats.json``."""
    return {"object_distances_m": [float(v) for v in od_m], "seed": int(seed),
            "grid": int(grid), "lens": str(lens)}


def back_cache_context_ok(stored, current: dict) -> bool:
    """True if ``stored`` (a context block) matches ``current`` (od rel 1e-12; rest exact)."""
    if not isinstance(stored, dict) or set(stored) != set(current):
        return False
    a = np.asarray(stored["object_distances_m"], dtype=np.float64)
    b = np.asarray(current["object_distances_m"], dtype=np.float64)
    if a.shape != b.shape or not np.allclose(a, b, rtol=1e-12, atol=0.0):
        return False
    return all(stored[k] == current[k] for k in ("seed", "grid", "lens"))
