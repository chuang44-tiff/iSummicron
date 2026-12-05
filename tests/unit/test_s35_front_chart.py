"""s35 Tier B B1: the front-of-focus field-edge highlight chart fixture.

Proofs over the numpy-only builder ``tests/fixtures/front_chart.py`` and one
switch-OFF render through the FIXED SYNTHETIC ENTRY (only
``extract_lidar_depth`` patched; lens 35, v2 tensor): offsets match to 1e-6 D
via the frozen ``scripts/s35/_s35common`` (read-only), the background and the
back controls are non-front, +1.6 and +2.0 D appear at r >= 0.8, every radius
is in all four quadrants with 8 azimuths, every control patch has radius
>= 1.5 x the scaled back K and overlaps no front light footprint, the front
plane is >= 200 x 200 px, the PNG carries no metadata, the build is
deterministic, and each back control light spreads (> 50 % of its net energy
outside its central 3x3).

Deliberate departures from the B1 spec (full text also in
``tests/fixtures/front_chart.py``); the first is WITHDRAWN — the user ruled
the 0.7 m trace-focus anchor on 2026-11-20 (STOP-5) and the chart conforms:

## DEVIATION (WITHDRAWN — RULED 2026-11-20, STOP-5)
SPEC: back controls "at the same |dD| (-0.4/-0.7/-1.0 D) ... at the back cap,
    -1.379 D ... labelled capped" (locked spec line 225).
DID: conforming. The user ruled (RULINGS.md 2026-11-20, STOP-5) that the
    chart's focus anchor moves to 0.7 m (the trace focus) so back controls
    match their front lights at -0.4, -0.7, -1.0 and -1.379 D. Only the
    +1.6 / +2.0 D controls sit at the tensor back cap, labelled 'capped'.
    test_controls_are_paired_and_labelled therefore asserts, per pair,
    c.dp == -min(f.dp, FC.BACK_CAP_DP) and c.capped == (f.dp > 1.379).
    The old all-capped build at the 1.5 m anchor is withdrawn; its
    recorded -0.4 D 40.5 % spread failure is a 1.5 m number, and NO
    CAUSAL CLAIM is made here that it was an anchor artefact.
    UPDATE (audit r3, user ruling 2026-11-20): the slow
    test_back_controls_spread_at_switch_off HAS now been executed at the
    0.7 m anchor by the auditor — verbatim: "control (1188,1882) dp
    -0.4000 D capped=False: outside 3x3 = 40.5%". The user ruled the -0.4 D
    control KEPT and EXEMPTED from the >50 % proof with the measured 40.5 %
    recorded (RULINGS.md 2026-11-20, audit r3 STOP-1); the other controls
    keep the >50 % proof, and no agent may lower the 50 % bar for them.
EVIDENCE: RULINGS.md "2026-11-20: Tier B audit r1 STOP rulings", STOP-5,
    and "2026-11-20: Tier B audit r3 STOP rulings", STOP-1;
    tests/fixtures/front_chart.py CONTROL_DP_BY_OFFSET; this file's slow
    test_back_controls_spread_at_switch_off prints the per-control
    outside-3x3 fractions (each non-exempt control must exceed 50 %, or it
    is a STOP).

## DEVIATION
SPEC: control "Beside each front light (on the adjacent azimuth slot)"
    (locked spec line 225).
DID: greedy nearest-feasible placement (tests/fixtures/front_chart.py
    _find_control): >= 147 px from every front light (patch 101 + footprint
    max(pf, pb) + 1), >= 210 px between controls, clear of tap/plane/subject,
    inside the frame; outer-ring controls land inboard at rf ~0.33-0.81.
WHY: the in-frame azimuth bands at rf 0.9/0.98 are ~16 deg/~2.4 deg wide with
    97-121 px ring spacing, so same-ring adjacency cannot respect the
    non-overlap rule; task instruction "build the maximum that fits, never
    overlap".
EVIDENCE: tests/fixtures/front_chart.py _find_control/_control_feasible;
    control (1188,1882) paired with the ring-0.8 light (937,1974).
0.7 m RE-CHECK (composite audit r2): STOP-5 changed only the ANCHOR
    constant; placement inputs are anchor-invariant, so this block
    stands, re-validated at 0.7 m by _self_check on every fast
    build_chart. The anchor-dependent >50 % spread proof is OUTSTANDING
    (slow, not executed this round).

## DEVIATION
SPEC: front plane "(+0.7 D, at least 200 x 200 px, at r ~ 0.5)" (line 229).
DID: 250 x 250 px at rf ~0.43 (row 1160, col 1240), the free corridor between
    the outer-ring corner bands; depth and minimum size met exactly.
WHY: the r ~ 0.5 diagonal corridor is occupied by ring lights whose
    footprints the plane must not overlap.
EVIDENCE: tests/fixtures/front_chart.py PLANE and _self_check
    (0.35 <= _rf(PLANE) <= 0.65).
0.7 m RE-CHECK (composite audit r2): anchor-invariant corridor
    geometry, same argument as the placement block above; re-validated
    by _self_check on every fast build_chart.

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
    SLOW split; this file's off_render fixture renders its own private
    front_chart_render_test.png (this file adds one slow s35 test of its
    own).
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

import contextlib
import io
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
_S35_SCRIPTS = ROOT / "scripts" / "s35"
if str(_S35_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_S35_SCRIPTS))

if not (_S35_SCRIPTS / "_s35common.py").is_file():
    pytest.skip("scripts/s35 absent (staged release tree)", allow_module_level=True)

import _s35common as C                                  # noqa: E402 (read-only)
from tests.fixtures import front_chart as FC            # noqa: E402


@pytest.fixture(scope="module")
def chart() -> FC.Chart:
    return FC.build_chart()


@pytest.fixture(scope="module")
def anchor_and_offsets(chart):
    """(anchor_m, front_offsets, front_pixel_mask) from the frozen helpers."""
    from summicron.depth.estimate import apply_tap_focus_shift
    _shifted, anchor = apply_tap_focus_shift(chart.depth, C.FIX_FOCUS, 0.7)
    anchor = float(anchor)
    return anchor, C.front_offsets(chart.depth, anchor), \
        C.front_pixel_mask_from(chart.depth, anchor)


# --------------------------------------------------------------------- layout
def test_anchor_is_the_0p7_m_trace_focus(chart):
    """STOP-5 (RULINGS 2026-11-20): the anchor is the trace focus, 0.7 m.
    FC.ANCHOR_M stores the EXACT float32 value the depth array holds
    (as in the 1.5 m build), so the anchor comparisons are strict:
    < 1e-9 / ==, no representation floor."""
    assert abs(chart.depth[FC.TAP_ROW, FC.TAP_COL] - FC.ANCHOR_M) < 1e-9
    tap3 = chart.depth[FC.TAP_ROW - 1:FC.TAP_ROW + 2,
                       FC.TAP_COL - 1:FC.TAP_COL + 2]
    assert float(np.median(tap3)) == float(np.float32(FC.ANCHOR_M))


def test_front_offsets_match_stated_to_1e_minus_6(chart, anchor_and_offsets):
    anchor, off, _mask = anchor_and_offsets
    # FC.ANCHOR_M IS the float32 tap value (float(np.float32(0.7)), as in
    # the 1.5 m build): the anchor checks are strict, no tolerance floor
    assert abs(anchor - FC.ANCHOR_M) < 1e-9, anchor
    assert anchor == float(np.float32(FC.ANCHOR_M)), anchor
    worst = 0.0
    for ln in chart.front_lights():
        worst = max(worst, abs(float(off[ln.row, ln.col]) - ln.dp))
    for c in chart.controls():
        worst = max(worst, abs(float(off[c.row, c.col]) - c.dp))
    assert worst <= 1e-6, worst


def test_background_and_controls_are_non_front(chart, anchor_and_offsets):
    _anchor, off, mask = anchor_and_offsets
    for c in chart.controls():
        assert not mask[c.row, c.col], c
        assert off[c.row, c.col] < 0.0, c
    # the dark field dominates the frame and is at the anchor (dp = 0)
    bg_px = np.isfinite(off) & (np.abs(off) < 1e-9)
    assert int(bg_px.sum()) > 0.5 * bg_px.size
    assert not (mask & bg_px).any()
    assert not mask[FC.TAP_ROW, FC.TAP_COL]      # in-focus patch under the tap
    # nothing else is front: the mask is exactly plane + front light footprints
    p = FC.PLANE
    expect = np.zeros((FC.H, FC.W), bool)
    expect[p["row"] - p["half"]:p["row"] + p["half"],
           p["col"] - p["half"]:p["col"] + p["half"]] = True
    for ln in chart.front_lights():
        expect[ln.row - 1:ln.row + 2, ln.col - 1:ln.col + 2] = True
    assert np.array_equal(mask, expect)


def test_deep_offsets_at_the_edge(chart):
    """+1.6 and +2.0 D appear at r >= 0.8 (the eps regime) in several
    azimuths, not only the corner diagonals."""
    edge = [ln for ln in chart.front_lights()
            if ln.kind == "front" and ln.radial_frac >= 0.8]
    dps = {round(ln.dp, 3) for ln in edge}
    assert 1.6 in dps and 2.0 in dps
    diag = float(np.degrees(np.arctan2((FC.H - 1) / 2.0, (FC.W - 1) / 2.0)))
    diag_azs = (diag, 180.0 - diag, 180.0 + diag, 360.0 - diag)
    off_diag = [ln for ln in edge
                if min(abs(ln.azimuth_deg - d) for d in diag_azs) > 1.0]
    assert len(off_diag) >= 2, "edge lights only on the corner diagonals"


def test_four_quadrants_and_azimuth_counts(chart):
    cy, cx = (FC.H - 1) / 2.0, (FC.W - 1) / 2.0
    for rf in FC.RADII:
        rs = [ln for ln in chart.front_lights()
              if ln.kind == "front" and ln.radial_frac == rf]
        assert len(rs) >= 8, (rf, len(rs))
        assert {(ln.row > cy, ln.col > cx) for ln in rs} == \
            {(True, True), (True, False), (False, True), (False, False)}, rf


def test_round_robin_every_edge_radius_carries_a_deep_light(chart):
    for rf in FC.RADII:
        if rf < 0.8:
            continue
        dps = {round(ln.dp, 3) for ln in chart.front_lights()
               if ln.kind == "front" and ln.radial_frac == rf}
        assert 1.6 in dps or 2.0 in dps, rf


# --------------------------------------------------------------------- patches
def test_control_lights_in_frame_and_discs_are_pure(chart):
    yy, xx = np.mgrid[0:FC.H, 0:FC.W]
    p, s = FC.PLANE, FC.SUBJECT
    for c in chart.controls():
        assert FC._MARGIN <= c.row < FC.H - FC._MARGIN
        assert FC._MARGIN <= c.col < FC.W - FC._MARGIN
        disk = (yy - c.row) ** 2 + (xx - c.col) ** 2 <= c.patch_r ** 2
        # the whole disc is at the control's back depth: a back-depth patch,
        # not a front region, not the tap patch, not the textured subject
        z_c = float(1.0 / (1.0 / FC.ANCHOR_M + c.dp))
        assert np.allclose(chart.depth[disk].astype(np.float64), z_c,
                           rtol=0, atol=1e-6), c
        assert not (disk & (chart.depth < np.float32(FC.ANCHOR_M))).any(), c
        rows, cols = np.nonzero(disk)
        assert not ((rows >= p["row"] - p["half"])
                    & (rows < p["row"] + p["half"])
                    & (cols >= p["col"] - p["half"])
                    & (cols < p["col"] + p["half"])).any(), c
        assert not ((rows >= s["y0"]) & (rows < s["y1"])
                    & (cols >= s["x0"]) & (cols < s["x1"])).any(), c
        assert not ((rows - FC.TAP_ROW) ** 2
                    + (cols - FC.TAP_COL) ** 2 <= FC.TAP_PATCH_R ** 2).any(), c


def test_control_patch_radius_vs_scaled_back_K(chart):
    scaled_k = max(3, int(round(FC.BACK_BOX * FC.W / FC.CORPUS_REF)) | 1)
    assert scaled_k == FC.BACK_K
    for c in chart.controls():
        assert c.patch_r >= 1.5 * scaled_k
        assert c.patch_r >= 50


def test_no_patch_overlaps_a_front_light_footprint(chart):
    footprint = max(FC.FRONT_PAD, FC.BACK_PAD) + 1     # max(pf, pb) + 1
    for c in chart.controls():
        for f in chart.front_lights():
            d = np.hypot(c.row - f.row, c.col - f.col)
            assert d >= c.patch_r + footprint, (c, f, float(d))


def test_controls_are_paired_and_labelled(chart):
    """STOP-5 (RULINGS 2026-11-20): paired same-|dD| controls; only the
    +1.6 / +2.0 D lights have their control at the tensor back cap."""
    ctrls = chart.controls()
    assert len(ctrls) == len(chart.front_lights())
    for c in ctrls:
        assert 0 <= c.control_of < len(chart.front_lights())
        f = chart.front_lights()[c.control_of]
        assert f.dp in FC.FRONT_OFFSETS_D
        # same |dD| as its front light, capped at the tensor back cap
        assert c.dp == FC.CONTROL_DP_BY_OFFSET[f.dp], (c, f)
        assert c.dp == -min(f.dp, FC.BACK_CAP_DP), (c, f)
        assert c.capped == (f.dp > FC.BACK_CAP_DP), (c, f)
    # the ruled control set is realised: -0.4 / -0.7 / -1.0 and -1.379 D
    assert {c.dp for c in ctrls} == {-0.4, -0.7, -1.0, FC.CAP_BACK_DP}
    assert sum(1 for c in ctrls if c.capped) == sum(
        1 for f in chart.front_lights() if f.dp > FC.BACK_CAP_DP)


def test_front_plane_and_subject_features(chart):
    p = FC.PLANE
    assert 2 * p["half"] >= 200
    # the plane really is a +0.7 D front region with lights inside it
    z_plane = float(1.0 / (1.0 / FC.ANCHOR_M + FC.PLANE_DP))
    assert abs(float(chart.depth[p["row"], p["col"]]) - z_plane) < 1e-6
    inner = [ln for ln in chart.front_lights() if ln.kind == "plane_light"]
    assert len(inner) >= 1
    for ln in inner:
        assert abs(ln.row - p["row"]) < p["half"] and \
            abs(ln.col - p["col"]) < p["half"]
    # isolated front lights over the sharp textured patch, away from any plane
    s = FC.SUBJECT
    iso = [ln for ln in chart.front_lights() if ln.kind == "isolated_light"]
    assert {round(ln.dp, 3) for ln in iso} == {1.0, 2.0}
    for ln in iso:
        assert s["y0"] <= ln.row < s["y1"] and s["x0"] <= ln.col < s["x1"]
        assert abs(ln.row - p["row"]) >= p["half"] or \
            abs(ln.col - p["col"]) >= p["half"]
    # the checkerboard patch is sharp (anchor depth, dp = 0)
    assert float(chart.depth[s["y0"] + 8, s["x0"] + 8]) == np.float32(FC.ANCHOR_M)
    # one silhouette light half over the patch edge
    sil = [ln for ln in chart.front_lights() if ln.kind == "silhouette_light"]
    assert len(sil) == 1
    ln = sil[0]
    inside = sum(1 for dc in (-1, 0, 1) if s["x0"] <= ln.col + dc < s["x1"])
    assert 0 < inside < 3, "silhouette light is not half over the patch"


# -------------------------------------------------------------------- files
def test_chart_is_deterministic():
    a, b = FC.build_chart(), FC.build_chart()
    assert a.image.tobytes() == b.image.tobytes()
    assert a.depth.tobytes() == b.depth.tobytes()
    la = [(ln.kind, ln.row, ln.col, ln.dp, ln.capped) for ln in a.lights]
    lb = [(ln.kind, ln.row, ln.col, ln.dp, ln.capped) for ln in b.lights]
    assert la == lb


def test_png_without_metadata(chart, tmp_path):
    from PIL import Image
    p = tmp_path / "front_chart.png"
    Image.fromarray(chart.image, "RGB").save(p)
    data = p.read_bytes()
    for marker in (b"eXIf", b"tEXt", b"iTXt", b"zTXt"):
        assert marker not in data, marker
    with Image.open(p) as im:
        assert im.info == {}
        assert np.array_equal(np.asarray(im.convert("RGB")), chart.image)
    assert chart.depth.dtype == np.float32
    assert float(chart.depth.min()) >= 0.1 and float(chart.depth.max()) <= 1000.0


def test_flat_light_over_untextured_background(chart):
    """USER RULING 2026-11-21 (RULINGS.md, "2026-11-21: Tier B audit r5
    STOP ruling"): the chart carries exactly ONE isolated front light of
    kind "flat_light" (FC.FLAT_KIND), dp +2.0 D (the probe-B0 item 2
    condition), over the FLAT untextured dark background at a moderate
    radial_frac 0.3-0.9: its annulus 2 <= r <= FLAT_ANNULUS_R (FRONT_PAD
    + 2 px, beyond both lenses' pf) is constant background image and
    anchor depth — no checker patch, plane, tap disk or control disc
    inside it; EXCLUSION_R clear of the plane, subject, tap patch and
    every other front light; every control centre FLAT_BG_MIN_SEP clear
    so its disc stays out of the annulus; and it owns a paired back
    control (the len(controls) == len(front_lights) invariant holds via
    _self_check on every build). The slow V2c gate for it lives in
    tests/unit/test_s35_front_inpaint.py and is gated on amp_at_light
    (luminance at the light / light value) at <= 0.0533 for lens 35 and
    <= 0.0199 for lens 50 (a miss there is a STOP); the 0.040137
    core/ring ceiling (CHART_CORE_CEIL) is RETIRED for this light and
    the V2 -> V2c drop is kept as its liveness check (user ruling
    2026-11-21, audit r7)."""
    flats = [ln for ln in chart.front_lights() if ln.kind == FC.FLAT_KIND]
    assert len(flats) == 1, flats
    assert flats[0].kind == "flat_light"
    fl = flats[0]
    assert round(fl.dp, 3) == 2.0, fl
    assert FC.FLAT_RF_RANGE[0] - 1e-3 <= FC._rf(fl.row, fl.col) \
        <= FC.FLAT_RF_RANGE[1] + 1e-3, fl
    # flat (constant) neighbourhood: background image, anchor depth
    yy, xx = np.mgrid[0:FC.H, 0:FC.W]
    rr = np.hypot(yy - fl.row, xx - fl.col)
    ann = (rr >= 2) & (rr <= FC.FLAT_ANNULUS_R)
    assert int(ann.sum()) > 0
    assert (chart.image[ann] == FC.BG_U8).all(), "annulus not flat image"
    assert (chart.depth[ann] == np.float32(FC.ANCHOR_M)).all(), \
        "annulus not anchor depth"
    # not on the subject, plane or tap patch, EXCLUSION_R clear of them
    s, p = FC.SUBJECT, FC.PLANE
    assert not (s["y0"] <= fl.row < s["y1"] and s["x0"] <= fl.col < s["x1"]), fl
    assert not (abs(fl.row - p["row"]) < p["half"]
                and abs(fl.col - p["col"]) < p["half"]), fl
    assert not (abs(fl.row - FC.TAP_ROW) < FC.TAP_PATCH_R
                and abs(fl.col - FC.TAP_COL) < FC.TAP_PATCH_R), fl
    for (r0, r1, c0, c1) in FC._region_keepouts():
        assert FC._pt_rect_dist(fl.row, fl.col, r0, r1, c0, c1) \
            >= FC.EXCLUSION_R, fl
    assert np.hypot(fl.row - FC.TAP_ROW, fl.col - FC.TAP_COL) \
        >= FC.TAP_PATCH_R + FC.EXCLUSION_R, fl
    # clear of every other front light and every control disc
    for f in chart.front_lights():
        if f is not fl:
            assert np.hypot(fl.row - f.row, fl.col - f.col) >= FC.EXCLUSION_R, \
                (fl, f)
    for c in chart.controls():
        assert np.hypot(fl.row - c.row, fl.col - c.col) \
            >= FC.FLAT_BG_MIN_SEP, (fl, c)
    # its paired back control
    paired = [c for c in chart.controls()
              if 0 <= c.control_of < len(chart.front_lights())
              and chart.front_lights()[c.control_of] is fl]
    assert len(paired) == 1, paired
    assert paired[0].dp == FC.CONTROL_DP_BY_OFFSET[2.0] == FC.CAP_BACK_DP
    assert paired[0].capped is True


# --------------------------------------------------------------------- render
@pytest.fixture(scope="module")
def off_render(chart):
    """One render, switch OFF, through the FIXED SYNTHETIC ENTRY (lens 35)."""
    if not C.front_field_present():
        pytest.skip("RenderOptions has no front_focus field (switch not wired)")
    from summicron.render.api import RenderOptions, render_image
    from PIL import Image
    # private copy: scripts/s35/make_front_chart.py owns front_chart.png, and
    # its background SLOW gate may run concurrently with other invocations
    png = C.FIXTURE_DIR / "front_chart_render_test.png"
    C.FIXTURE_DIR.mkdir(parents=True, exist_ok=True)
    Image.fromarray(chart.image, "RGB").save(png)
    try:
        opts = RenderOptions.canonical_bench(
            str(png), C.FIX_FOCUS, return_linear=True, save=False,
            depth_source="lidar", depth_guided="off", depth_mapping="diopter",
            depth_gain=1.0, hdr_source="none")
        opts = C.tensor_opts(opts, "v2", "35")
        opts = C.apply_front(opts, False)
    except C.Unavailable as e:
        pytest.skip(f"v2 tensor / switch unavailable: {e}")
    out, err = io.StringIO(), io.StringIO()
    with warnings.catch_warnings(record=True) as _rec, \
            C.patched_lidar(chart.depth), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        warnings.simplefilter("always")
        res = render_image(opts)
    assert res.output_linear is not None
    assert "front-focus" not in out.getvalue()       # switch OFF: branch skipped
    return np.ascontiguousarray(res.output_linear)


# USER RULING 2026-11-20 (RULINGS.md, Tier B audit r3 STOP-1): the -0.4 D
# control is KEPT and EXEMPTED from the > 50 % spread proof, with its
# measured value recorded: at the 0.7 m anchor the control at (1188, 1882)
# spreads 40.5 % (verbatim audit measurement: 40.52269322541723 %) of its
# net energy outside its central 3x3. The floor below only guards against a
# later regression of the exempted control (a collapsed, un-spread light);
# it is NOT the proof — the > 50 % proof stays for the -0.7, -1.0 and
# -1.379 D controls, and no agent may lower the 50 % bar for them.
MEASURED_NEG04_OUTSIDE_3X3 = 0.405
NEG04_REGRESSION_FLOOR = 0.40


@pytest.mark.slow
def test_back_controls_spread_at_switch_off(chart, off_render):
    """Every back control light spreads: > 50 % of its net energy is outside
    its central 3x3 (the reason each control owns a back-depth disc patch).
    The -0.4 D control is the user-ruled exception at the 0.7 m anchor:
    exempt from the > 50 % proof, measured 40.5 % recorded above
    (RULINGS.md 2026-11-20, audit r3 STOP-1); every other control keeps the
    proof and a miss there is a STOP, never a looser bar."""
    lin = off_render
    assert lin.shape[:2] == (FC.H, FC.W)
    lum = 0.2126 * lin[..., 0] + 0.7152 * lin[..., 1] + 0.0722 * lin[..., 2]
    bg = float(np.median(lum[8:40, 8:40]))
    yy, xx = np.mgrid[0:FC.H, 0:FC.W]
    worst = 1.0
    n_proof = 0
    n_exempt = 0
    for c in chart.controls():
        disk = (yy - c.row) ** 2 + (xx - c.col) ** 2 <= c.patch_r ** 2
        net = np.maximum(lum - bg, 0.0)
        total = float(net[disk].sum())
        centre = float(net[c.row - 1:c.row + 2, c.col - 1:c.col + 2].sum())
        frac_out = 1.0 - (centre / total if total > 0 else 1.0)
        print(f"control ({c.row},{c.col}) dp {c.dp:+.4f} D "
              f"capped={c.capped}: outside 3x3 = {100.0 * frac_out:.1f}%")
        assert total > 0.0, c
        if abs(c.dp - (-0.4)) < 1e-9:
            # ruled exemption (audit r3 STOP-1): the control stays rendered
            # and printed, must still spread (regression floor 0.40 against
            # the recorded measurement 40.5 %), but the > 50 % proof is
            # exempted here by the user.
            n_exempt += 1
            print(f"control ({c.row},{c.col}) dp {c.dp:+.4f} D: EXEMPT from "
                  "the > 50 % proof (user ruling 2026-11-20, audit r3 "
                  "STOP-1); recorded measurement 40.5 %")
            assert frac_out >= NEG04_REGRESSION_FLOOR, \
                (c.row, c.col, 100.0 * frac_out, MEASURED_NEG04_OUTSIDE_3X3)
            continue
        n_proof += 1
        worst = min(worst, frac_out)
        assert frac_out > 0.5, (c.row, c.col, 100.0 * frac_out)
    assert n_proof > 0 and n_exempt > 0, (n_proof, n_exempt)
    assert worst > 0.5
