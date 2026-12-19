"""Pure (numpy-only) helpers for the PSF tensor build gates. No optiland import."""
from __future__ import annotations

import math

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


def gb_verdict_text(v) -> str:
    """The verdict part of the build's ``G-B`` log line."""
    if v is True:
        return "PASS"
    if v == "N/A":
        return "N/A (s37 custom --back-diopters; see G-B-FAR / G-B-FRONT)"
    return "FAIL (STOP: a miss is a STOP for the user, never a re-pin)"


def gb_far_ok(far_sha: str, d0_sha: str, lens_key: str, d0_block=None, far_ref=None) -> bool:
    """G-B-FAR on precomputed hex digests (this module stays numpy-only; the caller hashes):
    ``far_sha`` = sha256 of float32 ``kernels[:, -1]`` must equal the 0.5.3 far sha of the lens, and
    the d0 node must be the strict S2 delta. With ``d0_block`` (``kernels[:, 0]``; the build
    always passes it) that is :func:`strict_delta_block` at the tensor's own box; without it,
    ``d0_sha`` must be the 183-box delta sha (``8254e113...``). ``far_ref`` (s39b item 13)
    overrides the reference far sha: the digest derived from the shipped npz."""
    d0_ok = str(d0_sha) == D0_DELTA_SHA256 if d0_block is None else strict_delta_block(d0_block)
    ref = FAR_NODE_SHA256[str(lens_key)] if far_ref is None else far_ref
    # a far node that IS the S2 delta is degenerate for every key (a derived reference cannot tell)
    far_not_delta = str(far_sha) not in (D0_DELTA_SHA256, str(d0_sha))
    return str(far_sha) == str(ref) and d0_ok and far_not_delta


GB_FAR_SELF_CONSISTENCY = ("G-B-FAR (self-consistency: the rebuild reproduces the shipped far "
                           "node; not an independent pin)")


def gb_far_wording(lens_key, lens_artifacts=()) -> str:
    """Label of the G-B-FAR log/manifest line (s39b C5): a registry key without a
    ``FAR_NODE_SHA256`` literal is self-consistency only; 35/50 keep the plain wording."""
    if str(lens_key) in lens_artifacts and str(lens_key) not in FAR_NODE_SHA256:
        return GB_FAR_SELF_CONSISTENCY
    return "G-B-FAR"


def resolve_far_ref(lens_key: str, shipped_far, lens_artifacts=()):
    """The reference far sha for ``lens_key``, or None when the key is outside the registry
    (the literal rules, as before s39b). For a registry key ``shipped_far[key]`` (the sha256 of
    the shipped npz's float32 ``kernels[:, -1]``, hashed by the builder) is required: a
    missing/None/non-hex entry hard-fails (C2); a key with a literal must match it (C1)."""
    key = str(lens_key)
    if key not in lens_artifacts:
        return None
    sf = (shipped_far or {}).get(key)
    if not (isinstance(sf, str) and len(sf) == 64 and all(c in "0123456789abcdef" for c in sf)):
        raise SystemExit(f"FAIL: G-B-FAR: shipped npz for lens {key} missing/unreadable/v1")
    if key in FAR_NODE_SHA256 and sf != FAR_NODE_SHA256[key]:
        raise SystemExit(f"FAIL: G-B-FAR literal != shipped npz far node for lens {key}")
    return sf


def gb_front_ok(front_sha: str, lens_key: str, pins: dict) -> bool:
    """G-B-FRONT: ``kernels_front_sha256`` equals ``KERNELS_FRONT_SHA256[lens]`` (``pins`` AST-read
    by the build script from ``summicron/render/_artifacts.py``)."""
    return str(front_sha) == str(pins[str(lens_key)])


# --------------------------------------------------------------------------- s38 lens identity
def strict_delta_block(block) -> bool:
    """True if ``block`` (``kernels[:, 0]``) is the float32 S2 delta of its OWN box: shape
    ``(12, K, K)`` with K odd, byte for byte one centred 1.0 per radial bin."""
    b = np.asarray(block)
    # R == 12 is the schema's fixed radial geometry (ray_kernel.RADIAL_EDGES); this module is
    # numpy-only and cannot import it. A schema with another bin count must change it here.
    if b.dtype != np.float32 or b.ndim != 3 or b.shape[0] != 12 or b.shape[1] != b.shape[2] \
            or b.shape[1] % 2 == 0:
        return False
    want = np.zeros(b.shape, dtype=np.float32)
    want[:, b.shape[1] // 2, b.shape[2] // 2] = 1.0
    return b.tobytes() == want.tobytes()


def pinned_in(lens_key: str, kernels_pins, front_pins, lens_artifacts=()) -> list:
    """Names of the tables that already hold ``lens_key``. A lens in any of them is shipped:
    never first-built, and a hard fail if one of its pins is missing."""
    tables = (("KERNELS_SHA256", kernels_pins), ("KERNELS_FRONT_SHA256", front_pins),
              ("FAR_NODE_SHA256", FAR_NODE_SHA256), ("LENS_ARTIFACTS", lens_artifacts))
    return [name for name, table in tables if str(lens_key) in table]


_LETTERS = "abcdefghijklmnopqrstuvwxyz"
_KEY_CHARS = _LETTERS + "0123456789_"


def check_lens_key(lens_key, kernels_pins=(), front_pins=(), lens_artifacts=()) -> None:
    """The one ``--lens-key`` validator. A new id matches ``^[a-z][a-z0-9_]*$``; an id that starts
    with a digit is valid only if some table already holds it (the legacy ``35`` / ``50``).
    ``default`` is never an id."""
    key = lens_key
    ok = (isinstance(key, str) and bool(key) and key != "default"
          and all(c in _KEY_CHARS for c in key)
          and (key[0] in _LETTERS or bool(pinned_in(key, kernels_pins, front_pins, lens_artifacts))))
    if not ok:
        raise SystemExit(f"FAIL: invalid --lens-key {ascii(key)}: a new id is [a-z][a-z0-9_]* "
                         "(not 'default'); digit-first ids exist only where already pinned")


def check_lens_identity(lens_key, lens_id, first_build: bool, schema: int, custom_back: bool,
                        kernels_pins: dict, front_pins: dict, lens_artifacts=(),
                        env_half_field_deg=None, json_half_field_deg=None) -> None:
    """``--lens-key`` / ``--first-build`` preconditions, run before any ray is traced.

    ``lens_key`` is the ``LENS_ARTIFACTS`` id; ``lens_id`` the ``"lens_id"`` of the lens JSON.
    Every refusal raises ``SystemExit("FAIL: ...")``. With no key only ``--first-build`` is
    refused. When ``env_half_field_deg`` is given (the build gives it) the lens JSON's
    ``half_field_deg`` must equal it."""
    if lens_key is None:
        if first_build:
            raise SystemExit("FAIL: --first-build requires --lens-key")
        return
    check_lens_key(lens_key, kernels_pins, front_pins, lens_artifacts)
    key = lens_key
    if lens_id != key:
        raise SystemExit(f"FAIL: --lens-key {key!r} does not match the lens JSON \"lens_id\" "
                         f"{lens_id!r}")
    have = pinned_in(key, kernels_pins, front_pins, lens_artifacts)
    if first_build:
        if schema != 2:
            raise SystemExit("FAIL: --first-build requires --schema 2")
        if have:
            raise SystemExit(f"FAIL: --first-build refused: lens {key!r} is already pinned "
                             f"({', '.join(have)}); the G-B gates must run")
    else:
        _need_pins(key, have, schema, custom_back)
    if env_half_field_deg is not None and not (
            isinstance(json_half_field_deg, (int, float))
            and math.isclose(env_half_field_deg, json_half_field_deg, rel_tol=1e-9)):
        raise SystemExit(f"FAIL: --lens-key {key!r}: the build half field {env_half_field_deg} deg "
                         "(ISUMMICRON_BUILD_PSF_HALF_FIELD_DEG) != the lens JSON half_field_deg "
                         f"{json_half_field_deg!r}")


def _need_pins(key: str, have: list, schema: int, custom_back: bool) -> None:
    """Without ``--first-build`` a missing pin is a STOP."""
    need = ["KERNELS_SHA256"]
    if schema == 2:
        need.append("KERNELS_FRONT_SHA256")
        if custom_back:
            need.append("FAR_NODE_SHA256")
    # s39b U-4: a registry key (LENS_ARTIFACTS) derives its far node from the shipped npz
    missing = [n for n in need if n not in have
               and not (n == "FAR_NODE_SHA256" and "LENS_ARTIFACTS" in have)]
    if missing:
        raise SystemExit(f"FAIL: G-B STOP: lens {key!r} has no pin in {', '.join(missing)}"
                         + ("" if have else
                            "; a new lens is bootstrapped explicitly with --first-build"))


def assemble_gb_gates(custom_list, sha_ok: bool, pin_list, far_sha: str, d0_sha: str,
                      front_sha: str, lens_key: str, front_pins: dict, *,
                      first_build: bool = False, kernels_pins: dict | None = None,
                      d0_block=None, lens_artifacts=(), shipped_far=None) -> dict:
    """The G-B family as one pure dict (the build does ``gates.update`` of it).

    ``G-B`` is :func:`gb_status` (tri-state: ``"N/A"`` for a custom back list with no pinned
    twin, never a PASS). Only a custom list adds ``G-B-FAR`` (far node + strict S2 delta) and
    ``G-B-FRONT`` (``kernels_front_sha256`` pin), both plain bools.

    ``first_build`` (s38, explicit bootstrap of an unpinned lens): ``G-B``, ``G-B-FAR`` and
    ``G-B-FRONT`` are ``"N/A"`` and ``G-B-D0`` (the strict S2 delta) stays a live bool; it is
    refused for a shipped or already pinned key. Without it a missing pin is a STOP.
    ``d0_block`` is the tensor's ``kernels[:, 0]``: ``G-B-D0`` and ``G-B-FAR`` read the box from
    it (``G-B-D0`` without a block = FAIL). ``first_build`` requires ``kernels_pins``.
    ``shipped_far`` (s39b item 13): ``{key: sha256 of the shipped npz far node}`` hashed by the
    caller, required for every ``lens_artifacts`` key on the custom-list path (see
    :func:`resolve_far_ref`)."""
    check_lens_key(lens_key, kernels_pins or (), front_pins, lens_artifacts)
    if first_build:
        if kernels_pins is None:
            raise SystemExit("FAIL: --first-build needs the KERNELS_SHA256 table (kernels_pins)")
        check_lens_identity(lens_key, lens_key, True, 2, custom_list is not None, kernels_pins,
                            front_pins, lens_artifacts)
        return {"G-B": "N/A", "G-B-FAR": "N/A", "G-B-FRONT": "N/A",
                "G-B-D0": bool(d0_block is not None and strict_delta_block(d0_block))}
    out = {"G-B": gb_status(custom_list, sha_ok, pin_list)}
    if custom_list is not None:
        far_ref = resolve_far_ref(lens_key, shipped_far, lens_artifacts)
        if (far_ref is None and str(lens_key) not in FAR_NODE_SHA256) \
                or str(lens_key) not in front_pins:
            raise SystemExit(f"FAIL: G-B STOP: no G-B-FAR / G-B-FRONT pin for lens {str(lens_key)!r}")
        out["G-B-FAR"] = bool(gb_far_ok(far_sha, d0_sha, lens_key, d0_block, far_ref))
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
