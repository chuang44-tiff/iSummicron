"""s35 Tier B B1: the front-of-focus field-edge highlight chart (numpy only).

Deterministic, public, synthetic 1365 x 2048 chart for the front layers
(locked-spec-s35-composite.md, package B1). This module builds ARRAYS ONLY with
numpy: the uint8 image, the float32 metric depth in metres and a light table.
It imports nothing from scipy, PIL or summicron (the scripts/s33 chart
geometry is reimplemented here, not imported).

Layout (all 3x3 lights are white, value 1.0 linear; background is the dark
0.02 linear field):

* anchor ``ANCHOR_M`` = 0.7 m (the trace focus, Q13 ii; STOP-5 ruling
  2026-11-20) at the tap (0.50, 0.55); an in-focus grey patch
  of radius ``TAP_PATCH_R`` sits under the tap so the pipeline's 3x3 tap
  median is exactly float32(0.7) m. Everything outside the named regions is
  background at exactly float32(0.7) (dp = 0, NOT front).
* front 3x3 lights at radial_frac ``RADII`` with 8 azimuths per radius in all
  four quadrants, offsets from ``FRONT_OFFSETS_D`` assigned round-robin by
  azimuth, so every radius >= 0.8 carries at least one +1.6 D and one +2.0 D
  light.
* one back control light per front light, at the centre of its own back-depth
  disc patch (radius ``PATCH_R`` >= 1.5 x the scaled back kernel at 2048).
  Per the STOP-5 user ruling (2026-11-20) every control sits at the same
  |dD| as its front light: -0.4 / -0.7 / -1.0 D, and the +1.6 / +2.0 D
  lights sit at the tensor back cap, -1.379 D (``CAP_BACK_DP``), labelled
  'capped' — the chart never claims a same-|dD| control beyond the cap.
  (At the old 1.5 m anchor this was infeasible and all controls sat at
  z = 1000 m; the user ruled the anchor move instead.)
* a front PLANE region (+0.7 D, ``PLANE`` >= 200 x 200 px, r ~ 0.5) with 3x3
  lights inside it (kind 'plane_light'), isolated 3x3 front lights over the
  sharp textured patch (kind 'isolated_light', +1.0 and +2.0 D) away from any
  plane, and one silhouette light (kind 'silhouette_light') half over the
  edge of that patch.
* ONE flat-area isolated 3x3 front light, kind ``flat_light``
  (``FLAT_KIND``), +2.0 D (``FLAT_DP``, the probe-B0 item 2 condition),
  over the FLAT untextured dark background at a moderate radial_frac
  (``FLAT_RF_RANGE`` 0.3-0.9), found by the deterministic scan
  ``_flat_light`` and placed LAST in the construction order: every
  existing light and control keeps exactly its current position, depth
  and dp (the light table's first 78 rows are the unchanged previous
  build). It is ``EXCLUSION_R`` clear of the plane, subject, tap patch
  and every other front light, every control centre is
  ``FLAT_BG_MIN_SEP`` clear so its ``PATCH_R`` depth disc stays outside
  the flat neighbourhood, and the annulus 2 <= r <= ``FLAT_ANNULUS_R``
  (FRONT_PAD + 2 px) is constant background image and anchor depth.
  Added by the USER RULING 2026-11-21 (RULINGS.md, "2026-11-21: Tier B
  audit r5 STOP ruling", corrected by the audit r7 STOP rulings); the
  slow gate
  tests/unit/test_s35_front_inpaint.py::test_chart_sharp_core_v2_vs_v2c_gate
  gates it on amp_at_light (luminance at the light / light value) at
  <= 0.0533 for lens 35 and <= 0.0199 for lens 50 (a miss is a STOP),
  with the V2 -> V2c drop kept as its liveness check and the 0.040137
  core/ring ceiling (CHART_CORE_CEIL) RETIRED for it; the checker-patch
  isolated lights there are gated on the V2 -> V2c drop only, their V2c
  ratio recorded.

Determinism: pure arithmetic, no RNG; ``build_chart()`` is a pure function of
the constants in this module.

DEVIATIONS from the locked spec (package B1, locked-spec-s35-composite.md
section "B1 front-chart"); the auditor / user rules on these.

## DEVIATION (WITHDRAWN — RULED 2026-11-20, STOP-5)
SPEC: "a BACK control light at the same |dD| (-0.4/-0.7/-1.0 D). For the
    +1.6 and +2.0 D lights the control sits at the back cap, -1.379 D,
    and the chart metadata labels it capped" (line 225).
DID: conforming. The user ruled (RULINGS.md 2026-11-20, STOP-5): "the B1
    front chart's focus anchor moves to 0.7 m (the trace focus) so back
    controls match their front lights at -0.4, -0.7, -1.0 and -1.379 D".
    The old all-capped build existed because the fixed 1.5 m anchor made
    -0.7/-1.0/-1.379 D unrepresentable, and that 1.5 m build's r1 record
    has the -0.4 D control at 40.5 % outside 3x3. The ruled 0.7 m anchor
    makes the ruled control set representable, and it IS realised — the
    fast test_controls_are_paired_and_labelled gates -0.4/-0.7/-1.0/
    -1.379 D with the capped flags. NO CAUSAL CLAIM is made here about
    the 40.5 %: the >50 % spread proof is the slow
    test_back_controls_spread_at_switch_off, which has NOT been executed
    at the 0.7 m anchor this round (the audit commands run `-m
    "not slow"`, and this run has no execution tool) — its numbers are
    OUTSTANDING, not asserted; a miss when it runs is a STOP.
    CAP_BACK_DP = -1.379 now denotes the tensor's back cap (Q13 i), and
    only the +1.6 / +2.0 D controls sit there, labelled 'capped'.
EVIDENCE: RULINGS.md "2026-11-20: Tier B audit r1 STOP rulings", STOP-5;
    CONTROL_DP_BY_OFFSET and BACK_CAP_DP below; the spread proof is the
    slow test_back_controls_spread_at_switch_off — NOT EXECUTED this run
    (slow-marked, outside the audit commands): OUTSTANDING, a miss is a
    STOP when run.

## DEVIATION
SPEC: "Beside each front light (on the adjacent azimuth slot) a BACK
    control light" (line 225).
DID: controls are placed by the deterministic greedy search
    _find_control: nearest position that keeps the r=101 px patch
    >= PATCH_R + max(pf, pb) + 1 = 147 px from every front light,
    >= 210 px from every other control, clear of the tap patch, the
    front plane and the textured subject, inside the frame. For the
    outer rings this lands the control inboard at radial_frac
    ~0.33-0.81; each control's actual (radial_frac, azimuth) is in
    the light table.
WHY: at rf 0.9/0.98 the in-frame azimuth band per quadrant is only
    ~16 deg / ~2.4 deg wide and the rings are 97-121 px apart, so a
    control cannot be "beside" its light and still keep its patch
    clear of every front light footprint; the task's "build the
    maximum that fits, never overlap" instruction governs.
EVIDENCE: _find_control / _control_feasible and EXCLUSION_R below;
    built table, e.g. the ring-0.8 light (937, 1974) pairs with the
    control (1188, 1882) at rf ~0.81.
0.7 m RE-CHECK (composite audit r2): STOP-5 changed only the ANCHOR
    constant (depths and labels); the placement inputs — light table,
    plane rect, subject, tap patch, exclusion radii — are anchor-
    invariant, so this block stands unchanged, and _self_check (run by
    every build_chart, exercised by the fast chart tests the audit
    executes) re-validates these placement invariants at 0.7 m. The
    anchor-dependent consequence (the >50 % spread) is the slow proof,
    OUTSTANDING as recorded in the WITHDRAWN block above.

## DEVIATION
SPEC: "a front PLANE region (+0.7 D, at least 200 x 200 px, at
    r ~ 0.5)" (line 229).
DID: the plane is 250 x 250 px at radial_frac ~0.43 (row 1160, col
    1240), in the free azimuth corridor between the outer-ring corner
    bands; depth (+0.7 D) and the minimum size are met exactly.
WHY: the r ~ 0.5 corridor through the corner diagonals is occupied by
    ring lights whose footprints the plane must not overlap.
EVIDENCE: PLANE below and the _self_check assert
    0.35 <= _rf(PLANE) <= 0.65.
0.7 m RE-CHECK (composite audit r2): anchor-invariant by the same
    argument as the control-placement block above (the plane rect and
    the corridor geometry do not depend on ANCHOR_M; only depths do);
    _self_check re-runs the 0.35 <= _rf(PLANE) <= 0.65 assert and the
    +0.7 D depth on every fast build_chart.

## DEVIATION
SPEC: section 5 items 4-5 (gate_exact --mode default; pytest -k s35 all /
    FAST / SLOW "9 passed"; ruff) belong to the package's proofs; the make
    script's old comment claimed "items 1-3" while implementing 1-2.
DID: scripts/s35/make_front_chart.py obligation_proofs runs items 1-5
    (items 1-3 as git-diff untouched checks incl. scripts/release/,
    release/public-overlay/, the named scripts/s33 gate files,
    tests/fixtures/defocus.py, tests/fixtures/truth.py and the frozen golden
    manifest, in both modes). In full mode gate_exact, the FAST split
    (-m "not slow", 20.14 s) and ruff are waited on inline; the s35 SLOW
    split and the SLOW pin gate (tests/unit/test_back_compat_canonical.py +
    tests/unit/test_default_equals_explicit.py -m slow, pinned "9 passed")
    run as section-5 background commands under runs/s35_front/gate-logs/
    with a tree-keyed .done sentinel — fail-closed: the proof passes only
    for a completed exit-0 run of THIS exact tree, a missing/stale sentinel
    launches the run and fails with "re-run to verify", a completed non-zero
    run is never relaunched. The full -k s35 run is covered by the FAST +
    SLOW split; this chart's render proof and the test's off_render each
    read their own private PNG.
WHY: the harness caps the make script at 600 s while the SLOW split is
    ~1010 s (g_s35.log 1090.16 s minus FAST 20.14 s) and the pin gate
    518.30-598.63 s STANDALONE (a5_slow.log, preflight-slow.log) — an
    inline wait is physically impossible (round N-1: TIMEOUT after 600s;
    round N: slow wait killed at 420 s, exit -9). A time TTL would let a
    stale sentinel approve edited code, so the sentinel is keyed to tree
    content; background + .log/.done is this section's own gate-logs
    protocol.
EVIDENCE: scripts/s35/make_front_chart.py obligation_proofs/_bg_ensure/
    _bg_proof/_tree_key; runs/s35_front/gate-logs/{g_s35.log:5,
    preflight-slow.log:20, a5_slow.log:20}.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ------------------------------------------------------------------ constants
H, W = 1365, 2048                       # harness FIX size
TAP = (0.50, 0.55)                      # (x, y) normalised, anchor tap
# STOP-5 (RULINGS 2026-11-20): the focus anchor is the trace focus, 0.7 m
# (Q13 ii — every trace is focused at 0.7 m), so the back controls match
# their front lights at -0.4 / -0.7 / -1.0 and -1.379 D.
ANCHOR_M = 0.7   # the ruled nominal: 0.7 m, the 0.7 m anchor of item 5
# The metric depth array stores np.float32 values, so the effective
# constant is the EXACT float32 value that array holds (the 1.5 m build's
# float(np.float32(1.5)) is exactly representable; 0.7 is not — its
# float32 value is 0.699999988079071). Rebinding here keeps every anchor
# check strict (< 1e-9 / ==) at the stored value, with no representation
# floor and no loosened tolerance.
ANCHOR_M = float(np.float32(ANCHOR_M))
BG_LINEAR = 0.02                        # dark field, as the s33 chart

CORPUS_REF = 5712                       # pix_scale = max(H, W) / 5712
BACK_BOX = 183                          # v2 back box (tensors-v2-manifest.json)
FRONT_BOX = 251                         # v2 lens-35 front box
PIX_SCALE = max(H, W) / CORPUS_REF
BACK_K = max(3, int(round(BACK_BOX * PIX_SCALE)) | 1)    # 67 at 2048
FRONT_K = max(3, int(round(FRONT_BOX * PIX_SCALE)) | 1)  # 91 at 2048
BACK_PAD = BACK_K // 2                  # 33
FRONT_PAD = FRONT_K // 2                # 45

PATCH_R = -(-3 * BACK_K // 2)           # ceil(1.5 * BACK_K) = 101 >= 50
FOOTPRINT_R = max(FRONT_PAD, BACK_PAD) + 1   # the support of one front light
EXCLUSION_R = PATCH_R + FOOTPRINT_R     # a patch centre vs any front light
CONTROL_MIN_SEP = 2 * PATCH_R + 8       # patches of two controls never overlap

# USER RULING 2026-11-21 (RULINGS.md, Tier B audit r5 STOP ruling, as
# corrected by the audit r7 STOP rulings): ONE isolated chart light over
# a FLAT untextured area. The probe-B0 item 2 condition is reproduced as
# to the depth (dp +2.0 D); its measurement window was NOT a flat diffuse
# background (item2.json:5138 is tag light1_2.0_r0.9_br over the textured
# FF fixture), so this light is gated on amp_at_light (luminance at the
# light / light value) in tests/unit/test_s35_front_inpaint.py:
# <= 0.0533 lens 35, <= 0.0199 lens 50, the V2 -> V2c drop kept as its
# liveness check; the core/ring ceiling CHART_CORE_CEIL (0.040137) is
# RETIRED for it.
FLAT_KIND = "flat_light"                # the light table kind of this light
FLAT_DP = 2.0                           # probe-B0 item 2 (+2.0 D)
FLAT_RF_RANGE = (0.30, 0.90)            # "moderate radial_frac" window
FLAT_ANNULUS_R = FRONT_PAD + 2          # flat neighbourhood radius (47 px,
                                        # > every lens' pf: 45/43 per
                                        # tensors-v2-manifest.json)
# a control's 101 px depth disc must stay OUTSIDE that neighbourhood
FLAT_BG_MIN_SEP = PATCH_R + FLAT_ANNULUS_R + 1      # 149
BG_U8 = int(np.clip(np.round(BG_LINEAR * 255.0), 0, 255))   # background u8

TAP_PATCH_R = 70
TAP_ROW, TAP_COL = int(TAP[1] * H), int(TAP[0] * W)      # (750, 1024)

FRONT_OFFSETS_D = (0.4, 0.7, 1.0, 1.6, 2.0)
# STOP-5 (RULINGS 2026-11-20, user): with the anchor at the trace focus
# (0.7 m) every control sits at the same |dD| as its front light:
# -0.4 / -0.7 / -1.0 D, and the +1.6 / +2.0 D lights sit at the tensor's
# back cap, -1.379 D (Q13 i), labelled 'capped' — the chart never claims a
# same-|dD| control beyond the cap (locked spec line 225, now unruled at the
# new anchor; the old all-capped deviation at 1.5 m is withdrawn).
# z of the capped control = 1/(1/0.7 + 1.379) = 20.17 m, inside [0.1, 1000].
BACK_CAP_DP = 1.379                     # the ruled back cap (Q13 i)
CAP_BACK_DP = -BACK_CAP_DP              # -1.379 D
CONTROL_DP_BY_OFFSET = {0.4: -0.4, 0.7: -0.7, 1.0: -1.0,
                        1.6: CAP_BACK_DP, 2.0: CAP_BACK_DP}

RADII = (0.5, 0.8, 0.9, 0.98)
# Quadrant-local azimuth pairs (deg from +x); each is mirrored to the four
# quadrants -> 8 azimuths per radius, every radius in all four quadrants. The
# 0.9 / 0.98 pairs sit inside the narrow in-frame bands near the corner
# diagonals of a 3:2 frame.
QUAD_AZ = {0.5: (15.0, 45.0), 0.8: (15.0, 40.0),
           0.9: (24.0, 36.0), 0.98: (32.5, 33.8)}

# Front plane (+0.7 D), lower-right corridor, centre radius ~0.5.
PLANE = dict(col=1240, row=1160, half=125)      # 250 x 250 px
PLANE_DP = 0.7
# Sharp textured patch (checkerboard at the anchor depth), upper-centre.
SUBJECT = dict(x0=893, x1=1153, y0=18, y1=238)  # col half-open, row half-open

_MARGIN = 2                             # 3x3 light centre must keep this margin


def _z_for_dp(dp: float) -> np.float32:
    """float32 metres for a signed diopter offset from the anchor (+ = front)."""
    return np.float32(1.0 / (1.0 / ANCHOR_M + float(dp)))


def _quad_azimuths(a: float) -> tuple[float, ...]:
    """The four quadrant mirrors of a first-quadrant azimuth."""
    return (a, 180.0 - a, 180.0 + a, 360.0 - a)


def _light_xy(rf: float, az_deg: float) -> tuple[int, int]:
    """(row, col) of the light at radial_frac rf, azimuth az_deg from +x."""
    cy, cx = (H - 1) / 2.0, (W - 1) / 2.0
    half = float(np.hypot(cy, cx))
    t = np.radians(az_deg)
    return (int(round(cy + rf * half * np.sin(t))),
            int(round(cx + rf * half * np.cos(t))))


@dataclass
class Light:
    """One entry of the chart light table."""
    kind: str                    # front | back_control | plane_light |
                                 # isolated_light | silhouette_light |
                                 # flat_light (FLAT_KIND, ruling 2026-11-21)
    row: int
    col: int
    radial_frac: float
    azimuth_deg: float
    dp: float                    # signed diopter offset from the anchor
    capped: bool = False         # True: control at the scene depth cap
    control_of: int = -1         # light-table index of the paired front light
    patch_r: int = 0             # disc-patch radius (back controls only)


@dataclass
class Chart:
    image: np.ndarray            # (H, W, 3) uint8
    depth: np.ndarray            # (H, W,) float32 metres in [0.1, 1000]
    lights: list[Light] = field(default_factory=list)

    def front_lights(self) -> list[Light]:
        return [ln for ln in self.lights
                if ln.kind in ("front", "plane_light", "isolated_light",
                              "silhouette_light", FLAT_KIND)]

    def controls(self) -> list[Light]:
        return [ln for ln in self.lights if ln.kind == "back_control"]


# --------------------------------------------------------------------- search
def _in_frame(row: int, col: int) -> bool:
    return _MARGIN <= row < H - _MARGIN and _MARGIN <= col < W - _MARGIN


def _pt_rect_dist(row: int, col: int, r0: int, r1: int, c0: int, c1: int) -> float:
    """Distance from a point to a half-open row/col rectangle (0 if inside)."""
    dr = max(r0 - row, 0, row - (r1 - 1))
    dc = max(c0 - col, 0, col - (c1 - 1))
    return float(np.hypot(dr, dc))


def _region_keepouts() -> list[tuple[int, int, int, int]]:
    """Rectangles a control patch may never touch (as (r0, r1, c0, c1))."""
    p = PLANE
    return [(p["row"] - p["half"], p["row"] + p["half"],
             p["col"] - p["half"], p["col"] + p["half"]),
            (SUBJECT["y0"], SUBJECT["y1"], SUBJECT["x0"], SUBJECT["x1"])]


def _control_feasible(row: int, col: int, fronts: list[Light],
                      placed: list[Light]) -> bool:
    if not _in_frame(row, col):
        return False
    for f in fronts:
        if np.hypot(row - f.row, col - f.col) < EXCLUSION_R:
            return False
    for c in placed:
        if np.hypot(row - c.row, col - c.col) < CONTROL_MIN_SEP:
            return False
    if np.hypot(row - TAP_ROW, col - TAP_COL) < PATCH_R + TAP_PATCH_R + 2:
        return False
    for (r0, r1, c0, c1) in _region_keepouts():
        if _pt_rect_dist(row, col, r0, r1, c0, c1) < PATCH_R + _MARGIN:
            return False
    return True


def _find_control(fl: Light, fronts: list[Light], placed: list[Light]) -> Light:
    """Greedy nearest feasible control position for front light ``fl``.

    Candidates are scanned from the front light's own (radial_frac, azimuth)
    slot outwards in fixed steps; the nearest position that respects every
    exclusion is taken, so the control is as "beside" its front light as the
    frame and the non-overlap rules allow. Never overlaps a front light
    footprint.
    """
    best = None
    for dr_step in range(0, 61):
        for sgn in ((1, -1) if dr_step else (1,)):
            rc = fl.radial_frac + sgn * 0.01 * dr_step
            if rc < 0.12 or rc > 0.985:
                continue
            for da in (0, 2, -2, 4, -4, 6, -6, 8, -8, 10, -10, 12, -12,
                       14, -14, 16, -16, 18, -18, 20, -20, 24, -24, 30, -30,
                       36, -36, 42, -42, 48, -48, 55, -55):
                row, col = _light_xy(rc, (fl.azimuth_deg + da) % 360.0)
                if best is not None and \
                        np.hypot(row - fl.row, col - fl.col) >= best[0]:
                    continue
                if _control_feasible(row, col, fronts, placed):
                    best = (float(np.hypot(row - fl.row, col - fl.col)),
                            row, col, rc, (fl.azimuth_deg + da) % 360.0)
    if best is None:
        raise RuntimeError(
            f"no feasible control position for {fl.kind} light at "
            f"(row {fl.row}, col {fl.col}), rf {fl.radial_frac}, "
            f"az {fl.azimuth_deg}")
    _dist, row, col, rc, ac = best
    dp_c = CONTROL_DP_BY_OFFSET[round(fl.dp, 3)]
    return Light(kind="back_control", row=row, col=col, radial_frac=rc,
                 azimuth_deg=ac, dp=dp_c, capped=(dp_c == CAP_BACK_DP),
                 control_of=-1, patch_r=PATCH_R)


# -------------------------------------------------------------------- builder
def _ring_lights() -> list[Light]:
    """The 4 radii x 8 azimuths of front field lights, offsets round-robin
    by azimuth so every radius >= 0.8 carries a +1.6 and a +2.0 D light."""
    lights: list[Light] = []
    for rf in RADII:
        azs = sorted({m for a in QUAD_AZ[rf] for m in _quad_azimuths(a)})
        assert len(azs) == 8, f"rf {rf}: {len(azs)} azimuths, want 8"
        for i, az in enumerate(azs):
            row, col = _light_xy(rf, az)
            assert _in_frame(row, col), f"rf {rf} az {az} out of frame"
            lights.append(Light(kind="front", row=row, col=col,
                                radial_frac=rf, azimuth_deg=az,
                                dp=FRONT_OFFSETS_D[i % len(FRONT_OFFSETS_D)]))
    return lights


def _rf(row: int, col: int) -> float:
    cy, cx = (H - 1) / 2.0, (W - 1) / 2.0
    return float(np.hypot(row - cy, col - cx) / np.hypot(cy, cx))


def _az(row: int, col: int) -> float:
    cy, cx = (H - 1) / 2.0, (W - 1) / 2.0
    return float(np.degrees(np.arctan2(row - cy, col - cx)) % 360.0)


def _extra_lights() -> list[Light]:
    """Plane lights (inside the +0.7 D plane), isolated lights over the sharp
    textured patch, and the silhouette light half over its edge."""
    p, s = PLANE, SUBJECT
    extras = []
    for drow, dcol in ((-55, -55), (55, -55), (-55, 55), (55, 55)):
        extras.append(Light(kind="plane_light", row=p["row"] + drow,
                            col=p["col"] + dcol,
                            radial_frac=_rf(p["row"] + drow, p["col"] + dcol),
                            azimuth_deg=_az(p["row"] + drow, p["col"] + dcol),
                            dp=PLANE_DP))
    extras.append(Light(kind="isolated_light", row=100, col=950,
                        radial_frac=_rf(100, 950), azimuth_deg=_az(100, 950),
                        dp=1.0))
    extras.append(Light(kind="isolated_light", row=160, col=1100,
                        radial_frac=_rf(160, 1100), azimuth_deg=_az(160, 1100),
                        dp=2.0))
    # silhouette: centre column is the patch's last column -> 2 px over the
    # textured patch, 1 px over the dark background (the half-over case).
    extras.append(Light(kind="silhouette_light", row=200, col=s["x1"] - 1,
                        radial_frac=_rf(200, s["x1"] - 1),
                        azimuth_deg=_az(200, s["x1"] - 1), dp=1.6))
    return extras


def _annulus_flat(img: np.ndarray, depth: np.ndarray,
                  row: int, col: int) -> bool:
    """True when 2 <= r <= FLAT_ANNULUS_R around (row, col) is the flat
    untextured dark background: constant background image value and the
    anchor depth (no checker patch, plane, tap disk or control disc inside
    it, and outside the light's own 3x3). Local window only — cheap enough
    for the fast build."""
    r0, r1 = row - FLAT_ANNULUS_R, row + FLAT_ANNULUS_R + 1
    c0, c1 = col - FLAT_ANNULUS_R, col + FLAT_ANNULUS_R + 1
    if r0 < 0 or c0 < 0 or r1 > H or c1 > W:
        return False
    yy, xx = np.mgrid[r0:r1, c0:c1]
    rr = np.hypot(yy - row, xx - col)
    ann = (rr >= 2) & (rr <= FLAT_ANNULUS_R)
    if not ann.any():
        return False
    if not bool((img[r0:r1, c0:c1][ann] == np.float32(BG_LINEAR)).all()):
        return False
    return bool((depth[r0:r1, c0:c1][ann] == np.float32(ANCHOR_M)).all())


def _flat_light(fronts: list[Light], controls: list[Light],
                img: np.ndarray,
                depth: np.ndarray) -> tuple[Light, Light]:
    """The ONE flat-area isolated front light (USER RULING 2026-11-21,
    RULINGS.md "2026-11-21: Tier B audit r5 STOP ruling"): kind FLAT_KIND,
    dp +2.0 D (the probe-B0 item 2 condition) over the flat untextured dark
    background, at a moderate radial_frac (FLAT_RF_RANGE), at least
    EXCLUSION_R from the plane, the subject, the tap patch and every other
    front light, every control at least FLAT_BG_MIN_SEP away (so its
    PATCH_R depth disc stays outside the FLAT_ANNULUS_R flat neighbourhood),
    with that neighbourhood constant (the _annulus_flat check on the base
    arrays). Deterministic scan of (radial_frac, azimuth) slots; the first
    feasible candidate wins and carries a paired back control found by the
    same greedy _find_control every other front light uses. Called AFTER
    the existing controls were placed, so nothing existing moves."""
    for rf100 in range(int(FLAT_RF_RANGE[0] * 100),
                       int(FLAT_RF_RANGE[1] * 100) + 1, 2):
        for az in range(0, 360, 5):
            row, col = _light_xy(rf100 / 100.0, float(az))
            if not _in_frame(row, col):
                continue
            if np.hypot(row - TAP_ROW, col - TAP_COL) \
                    < TAP_PATCH_R + EXCLUSION_R:
                continue
            if any(_pt_rect_dist(row, col, *rect) < EXCLUSION_R
                   for rect in _region_keepouts()):
                continue
            if any(np.hypot(row - f.row, col - f.col) < EXCLUSION_R
                   for f in fronts):
                continue
            if any(np.hypot(row - c.row, col - c.col) < FLAT_BG_MIN_SEP
                   for c in controls):
                continue
            if not _annulus_flat(img, depth, row, col):
                continue
            fl = Light(kind=FLAT_KIND, row=row, col=col,
                       radial_frac=_rf(row, col), azimuth_deg=_az(row, col),
                       dp=FLAT_DP)
            try:
                c = _find_control(fl, fronts + [fl], controls)
            except RuntimeError:
                continue         # this candidate cannot host a control; next
            if np.hypot(row - c.row, col - c.col) < FLAT_BG_MIN_SEP:
                continue         # the control disc would bite into the annulus
            return fl, c
    raise RuntimeError(
        "no feasible flat-background position for the flat_light front "
        "light (user ruling 2026-11-21)")


def build_chart() -> Chart:
    """(image uint8, depth float32 metres, light table). Pure, deterministic."""
    ring = _ring_lights()
    extra = _extra_lights()
    fronts = ring + extra

    # pairwise separation between all front lights (distinct 3x3 footprints)
    for i, a in enumerate(fronts):
        for b in fronts[i + 1:]:
            assert np.hypot(a.row - b.row, a.col - b.col) >= 20, (a, b)
    # ring front lights never sit on the plane / subject / tap regions
    for fl in ring:  # plane/isolated/silhouette lights sit there on purpose
        for (r0, r1, c0, c1) in _region_keepouts():
            assert _pt_rect_dist(fl.row, fl.col, r0, r1, c0, c1) \
                >= FOOTPRINT_R + _MARGIN, fl
        assert np.hypot(fl.row - TAP_ROW, fl.col - TAP_COL) \
            >= TAP_PATCH_R + FOOTPRINT_R + _MARGIN, fl

    # controls: most constrained first (outer rings), then the extras
    controls: list[Light] = []
    order = ([ln for ln in fronts if ln.radial_frac == 0.98]
             + [ln for ln in fronts if ln.radial_frac == 0.9]
             + [ln for ln in fronts if ln.radial_frac == 0.8]
             + [ln for ln in fronts if ln.radial_frac == 0.5]
             + [ln for ln in fronts if ln.kind != "front"])
    for fl in order:
        c = _find_control(fl, fronts, controls)
        c.control_of = fronts.index(fl)
        controls.append(c)

    # ------------------------------------------------------------- arrays
    img = np.full((H, W, 3), BG_LINEAR, dtype=np.float32)
    depth = np.full((H, W), np.float32(ANCHOR_M), dtype=np.float32)
    yy, xx = np.mgrid[0:H, 0:W]

    # in-focus grey patch under the tap (tap 3x3 median must be exactly
    # float32(ANCHOR_M), the 0.7 m trace focus per the STOP-5 ruling)
    tap_disk = (yy - TAP_ROW) ** 2 + (xx - TAP_COL) ** 2 <= TAP_PATCH_R ** 2
    img[tap_disk] = np.array([0.25, 0.25, 0.25], np.float32)

    # sharp textured (checkerboard) patch at the anchor
    chk = (((yy // 16) + (xx // 16)) % 2).astype(np.float32)
    sub = np.zeros((H, W), bool)
    sub[SUBJECT["y0"]:SUBJECT["y1"], SUBJECT["x0"]:SUBJECT["x1"]] = True
    img[sub] = (0.25 + 0.45 * chk[sub])[:, None] \
        * np.array([1.0, 0.9, 0.7], np.float32)

    # front plane at +0.7 D with a warm stripe texture
    p = PLANE
    plane = np.zeros((H, W), bool)
    plane[p["row"] - p["half"]:p["row"] + p["half"],
          p["col"] - p["half"]:p["col"] + p["half"]] = True
    stripes = (((xx + yy) // 24) % 2).astype(np.float32)
    img[plane] = (0.15 + 0.35 * stripes[plane])[:, None] \
        * np.array([0.9, 0.5, 0.2], np.float32)
    depth[plane] = _z_for_dp(PLANE_DP)

    # back control discs (dark like the background, only the depth differs)
    for c in controls:
        disk = (yy - c.row) ** 2 + (xx - c.col) ** 2 <= PATCH_R ** 2
        depth[disk] = _z_for_dp(c.dp)

    # flat-area isolated light (USER RULING 2026-11-21, RULINGS.md "2026-11-21:
    # Tier B audit r5 STOP ruling"): placed LAST in the construction order,
    # after every existing control was found, so every existing light and
    # control keeps exactly its current position, depth and dp — the first
    # 78 rows of the light table are the unchanged previous build (verified
    # against git HEAD by the wrapper; the scan and _find_control are pure
    # functions of this module's constants).
    flat, flat_c = _flat_light(fronts, controls, img, depth)
    flat_c.control_of = len(fronts)     # flat's position in front_lights()
    disk = (yy - flat_c.row) ** 2 + (xx - flat_c.col) ** 2 <= PATCH_R ** 2
    depth[disk] = _z_for_dp(flat_c.dp)

    # lights, painted last (all 3x3 white)
    for ln in list(fronts) + [flat] + list(controls) + [flat_c]:
        img[ln.row - 1:ln.row + 2, ln.col - 1:ln.col + 2, :] = 1.0
        depth[ln.row - 1:ln.row + 2, ln.col - 1:ln.col + 2] = _z_for_dp(ln.dp)

    image = np.clip(np.round(img * 255.0), 0, 255).astype(np.uint8)
    chart = Chart(image=image, depth=depth.astype(np.float32),
                  lights=list(fronts) + list(controls) + [flat, flat_c])
    _self_check(chart)
    return chart


def _self_check(ch: Chart) -> None:
    """Fail closed on every B1 design invariant."""
    assert ch.image.shape == (H, W, 3) and ch.image.dtype == np.uint8
    assert ch.depth.shape == (H, W) and ch.depth.dtype == np.float32
    assert float(ch.depth.min()) >= 0.1 and float(ch.depth.max()) <= 1000.0
    # tap 3x3 median is the anchor: ANCHOR_M stores the EXACT float32 value
    # the depth array holds (float(np.float32(0.7)) = 0.699999988079071, as
    # in the 1.5 m build), so the comparison is exact (==).
    tap3 = ch.depth[TAP_ROW - 1:TAP_ROW + 2, TAP_COL - 1:TAP_COL + 2]
    assert float(np.median(tap3)) == float(np.float32(ANCHOR_M))
    # offsets of every light match its stated dp to 1e-6 D (float64, the
    # _s35common.front_offsets formula reimplemented numpy-only)
    inv_a = 1.0 / ANCHOR_M
    for ln in ch.lights:
        off = 1.0 / float(ch.depth[ln.row, ln.col]) - inv_a
        assert abs(off - ln.dp) <= 1e-6, (ln.kind, ln.dp, off)
    # controls are back (offset < 0), capped flags consistent
    for c in ch.controls():
        assert c.dp < 0.0
        assert c.capped == (c.dp == CAP_BACK_DP)
        assert c.patch_r == PATCH_R and c.patch_r >= -(-3 * BACK_K // 2)
        assert c.patch_r >= 50
    # every front light has exactly one control
    assert len(ch.controls()) == len(ch.front_lights())
    # coverage: 8 azimuths per radius, all four quadrants, 1.6 and 2.0 D at
    # every radius >= 0.8
    cy, cx = (H - 1) / 2.0, (W - 1) / 2.0
    for rf in RADII:
        rs = [ln for ln in ch.front_lights()
              if ln.kind == "front" and ln.radial_frac == rf]
        assert len(rs) == 8
        quads = {(ln.row > cy, ln.col > cx) for ln in rs}
        assert len(quads) == 4, (rf, quads)
        if rf >= 0.8:
            dps = {round(ln.dp, 3) for ln in rs}
            assert 1.6 in dps and 2.0 in dps, (rf, dps)
    # plane is >= 200 x 200 and r ~ 0.5; subject patch is inside the frame
    assert PLANE["half"] * 2 >= 200
    assert 0.35 <= _rf(PLANE["row"], PLANE["col"]) <= 0.65
    s = SUBJECT
    assert s["y0"] >= 0 and s["y1"] <= H and s["x0"] >= 0 and s["x1"] <= W
    # no control patch overlaps a front light footprint
    for c in ch.controls():
        for f in ch.front_lights():
            assert np.hypot(c.row - f.row, c.col - f.col) >= EXCLUSION_R, (c, f)
    # flat-area isolated light (USER RULING 2026-11-21, RULINGS.md
    # "2026-11-21: Tier B audit r5 STOP ruling"): exactly one FLAT_KIND
    # light, +2.0 D (probe-B0 item 2), over the flat untextured dark
    # background — the annulus 2 <= r <= FLAT_ANNULUS_R of the FINAL chart
    # is constant background image and anchor depth (no patch, plane, tap
    # disk or control disc inside it), and it is EXCLUSION_R clear of the
    # plane, subject, tap patch and every other front light, every control
    # centre FLAT_BG_MIN_SEP clear so its disc stays out of the annulus.
    flats = [ln for ln in ch.lights if ln.kind == FLAT_KIND]
    assert len(flats) == 1, flats
    fl = flats[0]
    assert fl.dp == FLAT_DP, fl
    assert FLAT_RF_RANGE[0] - 1e-3 <= _rf(fl.row, fl.col) \
        <= FLAT_RF_RANGE[1] + 1e-3, fl
    for (r0, r1, c0, c1) in _region_keepouts():
        assert _pt_rect_dist(fl.row, fl.col, r0, r1, c0, c1) >= EXCLUSION_R, fl
    assert np.hypot(fl.row - TAP_ROW, fl.col - TAP_COL) \
        >= TAP_PATCH_R + EXCLUSION_R, fl
    for f in ch.front_lights():
        if f is not fl:
            assert np.hypot(fl.row - f.row, fl.col - f.col) >= EXCLUSION_R, \
                (fl, f)
    for c in ch.controls():
        assert np.hypot(fl.row - c.row, fl.col - c.col) >= FLAT_BG_MIN_SEP, \
            (fl, c)
    yy2, xx2 = np.mgrid[0:H, 0:W]
    rr = np.hypot(yy2 - fl.row, xx2 - fl.col)
    ann = (rr >= 2) & (rr <= FLAT_ANNULUS_R)
    assert int(ann.sum()) > 0
    assert (ch.depth[ann] == np.float32(ANCHOR_M)).all()
    assert (ch.image[ann] == BG_U8).all()


if __name__ == "__main__":  # tiny manual smoke print (numpy only)
    chart = build_chart()
    n_f = len(chart.front_lights())
    n_c = len(chart.controls())
    n_cap = sum(1 for c in chart.controls() if c.capped)
    print(f"front_chart {W}x{H}: {n_f} front lights, {n_c} controls "
          f"({n_cap} capped), BACK_K={BACK_K} PATCH_R={PATCH_R}")
