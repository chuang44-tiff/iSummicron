"""s35 Tier C (C5, package C5F): the stress family with front layers (Tier C
tests, no product code; locked-spec-s35-engines.md §3 C5, §4 G-C9 as amended
by RULINGS.md "2026-11-25: Tier C C5 stress rulings (user)").

The STRESS family (s33 amplitudes — L1 gain 8 and 16 on HDR 16x, 50x / 100x /
1000x lights at gain 2, the peak stamp on HDR 8x / 50x, the LDR peak patch 41,
lens 50 LDR peak on a dense small frame; the 1e5x light is out of scope, s33
ruling) with the lights moved into the FRONT plane (+1.0 D and +2.0 D), into
the field-edge annulus (rf > 0.8) and at the frame corner (H-4, 4) (Q12d);
every case also has a front light over the sharp subject and a front plane.
Every case has a BACK CONTROL row: the same light layout at back depth (same
|dD|, the tensor's back cap applied and labelled ``capped``), no front pixel.
The three OC-8 rows hdr50/100/1000_l1g2 and the lens-50 ps1 l1g8_hdr16 row use
the energy-conserving halo form of RULINGS 2026-11-25 rule (2) in BOTH twins
(see _stress_scene). Both lenses, tiled and gpu. Frames are small with a v2
tensor dict whose ``corpus_ref_long_edge`` gives pix_scale 0.35854 (front K
91 / 87, back K 67), plus one row per lens at pix_scale 1.0 (front K 251 /
243, N = 512) and one row per lens at a mixed-N scale (front N 512, back N
324).

GATE G-C9 — the rule of RULINGS 2026-11-25 (C5 stress), inherited 0.5.2 bound
(quote: "G-C9 stress ratio: inherit the 0.5.2 bound."):

(1) CONTROL rows — quote: "The CONTROL-row misses, and the C1 step-0b Q12d
    STOP, are ruled 0.5.2 behaviour, with their ratios recorded"; "The control
    rows are byte-equal between switch OFF and ON and to the 846e1e4 code."
    A CONTROL row is REPORTED with its p99.9 ratio (full frame and field-edge
    annulus, ``front_stress_ratio``) and asserted only to equal its own
    switch-OFF render byte-for-byte (the reference engine, the proven 0.5.2
    identity; the engine under test against its own switch-OFF render within
    the 1e-6 frozen-metric tolerance — the standing rule allows bit-identity
    only for the reference engine against its own switch-OFF render, so the
    engine leg uses a tolerance, never a ratio gate).

(2) FRONT rows — quote: "A FRONT row passes if its p99.9 ratio is at most
    max(1.5, the same scene's CONTROL ratio, the 0.5.2 gather-level ratio for
    that lens and region as measured on the same code). So the front pass
    adds no error beyond 0.5.2. All numbers are printed." gpu keeps its 7x
    rule on the same basis (the 7.0 floor of the max()). The per-pixel max
    (absolute value and the ratio) stays REPORTED, not gated (s33 final rule
    2026-11-13 r3). Ceilings are CEILINGS: nothing else is loosened; a miss is
    a STOP with numbers.

(3) OB-16 — quote: "New OB-16: peak bright stamp in the front scatter. With
    the switch ON, the non-default ``peak`` stamp (k/max(k)) in the scatter
    raises front-light energy 119x to 377x, and the float64 truth reproduces
    it. The default L1 stamp is fine." Recorded history: the measured
    front-energy ratios were 119x to 947x. Per user ruling OB-16 A
    (2026-12-02) the peak stamp now REFUSES whenever the front pass has front
    pixels: ``ValueError(PEAK_FRONT_REFUSAL)`` from
    ``summicron/render/_resolve.py``. The FRONT rows of peak_hdr8 /
    peak_hdr50 (both lenses) and lens 50 ldr_peak_patch41 /
    lens50_ldr_peak_dense therefore assert that ValueError with the exact
    ``PEAK_FRONT_REFUSAL`` text, on the reference render and on the engine
    under test, and NEVER disable or loosen the gate.

OC-8 layered-energy trips of the OLD layouts are pre-existing 0.5.2 (quote:
"OC-8 layered energy trips (hdr50/100/1000 controls, l1g8 lens 50 ps1
control): pre-existing 0.5.2. They are identical with the switch OFF and on
846e1e4. Their cause is that the back gather does not spread isolated
defocused-light energy onto sharp neighbours. Tier C swaps these rows for
energy-conserving stress layouts, keeping the same amplitudes up to 1000x.
A separate item for 0.5.4 covers this gather energy loss. The gate stays as it
is."); the old trip numbers are recorded in _OC8_OLD_LAYERED_TRIPS below.

Sensitivity obligations (without them the ratio can pass vacuously):
(a) truth agreement: on one NON-stress front case per lens (fg-type, L1 gain
    2, LDR), reference-vs-truth p99.9 e <= 1e-6 — above that the truth is not
    round-off-close: STOP;
(b) planted error: ``truth + k*(ref - truth)`` FAILS the assert function at
    k = 2 (tiled rule) and k = 8 (gpu rule); k = 1 PASSES (fast, synthetic);
(c) control rows vs s33: one control layout per lens prints the render-level
    control ratio beside the s33 GATHER-level ratio (``tests/fixtures/
    truth.stress_ratio``) and beside the C1 step-0b numbers (parsed from
    ``runs/s35_front/gate-logs/tierC/c1-q12d.log``; reported, not gated);
(d) preconditions asserted: the back view of every stress scene is hole-free
    (``acc_alpha >= 0.02`` everywhere — ``truth_gather`` covers hole-free
    scenes only), the scene has front pixels, the front rows run (for an
    OB-16 row the gate raise itself proves the front pass ran).

A reference render-gate raise (energy, W1, NaN, Inf) on a stress case that is
not an expected OB-16 trip is reported as OC-8 with numbers — never dropped
silently, never run with a gate disabled.

Fast (unmarked) tests carry "sensitivity" / "planted" / "precond" in their
names and need no render. Render rows are marked slow; gpu rows are also
marked gpu and skip with a printed reason where mlx is absent (no mlx import
at module level).
"""
from __future__ import annotations

import contextlib
import io
import json
import re
from pathlib import Path

import numpy as np
import pytest

import summicron
from summicron.render import convolve
from summicron.render import _tile_schedule as ts
from tests.fixtures import tolerance as tol
from tests.fixtures.front_stress_truth import truth_front_render
from tests.fixtures.truth import stress_ratio as gather_stress_ratio
from tests.unit.test_s33_tiled_core import _gather_kwargs, _run_ref, _run_tiled
from tests.unit.test_s33_tiled_field_character import build_chart

ROOT = Path(__file__).resolve().parents[2]
TREE = str(ROOT)

# G-C9 ceilings (s33 rulings, verbatim; never loosened; RULINGS 2026-11-25
# (C5 stress) inherits the 0.5.2 bound through the max() FRONT rule of
# assert_front_stress — the base ceiling below is its floor).
TILED_RATIO_CEILING = 1.5   # ruling R-B2 r3: p99.9 ratio only
GPU_RATIO_CEILING = 7.0     # user ruling 2026-11-14
_FLOOR = 1e-9               # truth.py reference-error floor (divide guard)

PS_2048 = 2048.0 / 5712.0   # 0.35854 — the ruled 2048-geometry scale
BRIGHT_THRESH = 0.5         # the s33 stress chart bright-pass threshold

# The stress family, s33 amplitudes (none reduced to pass):
# name -> (amplitude, bright_stamp_gain, patch side or None)
STRESS_FRONT = {
    "l1g8_hdr16": (16.0, 8.0, None),
    "l1g16_hdr16": (16.0, 16.0, None),
    "hdr50_l1g2": (50.0, 2.0, None),
    "hdr100_l1g2": (100.0, 2.0, None),
    "hdr1000_l1g2": (1000.0, 2.0, None),
    "peak_hdr8": (8.0, None, None),
    "peak_hdr50": (50.0, None, None),
    "ldr_peak_patch41": (1.0, None, 41),
    "lens50_ldr_peak_dense": (1.0, None, None),   # dense small-frame, lens 50
}
LENS_ONLY = {"lens50_ldr_peak_dense": ("50",)}

# (scale name) -> ((h, w), pix_scale target). corpus_ref_long_edge is set so
# the C5 method (small frame at the ruled scale) holds; asserted per row.
SCALES = {
    "small": ((384, 512), PS_2048),          # front K 91/87, back K 67, N 324
    "ps1": ((300, 336), 1.0),                # front K 251/243, N 512
    "mixed": ((260, 290), 2600.0 / 5712.0),  # front N 512, back N 324
}

# ---------------------------------------------------------------------------
# RULINGS 2026-11-25 (C5 stress) rule (2): the OC-8 layered-energy trips.
# Quote: "OC-8 layered energy trips (hdr50/100/1000 controls, l1g8 lens 50
# ps1 control): pre-existing 0.5.2. They are identical with the switch OFF and
# on 846e1e4. Their cause is that the back gather does not spread isolated
# defocused-light energy onto sharp neighbours. Tier C swaps these rows for
# energy-conserving stress layouts, keeping the same amplitudes up to 1000x.
# A separate item for 0.5.4 covers this gather energy loss. The gate stays as
# it is."
# The rows swapped for the energy-conserving depth layout in BOTH twins (same
# amplitudes 50 / 100 / 1000 / 16, same stamp gains, same light positions; a
# same-depth halo block per defocused light, see _stress_scene):
_SWAPPED_ROWS = {"hdr50_l1g2", "hdr100_l1g2", "hdr1000_l1g2"}
# ps1 swap: ONLY the lens-50 ps1 l1g8_hdr16 row (the ruling names exactly
# this layout; the lens-35 ps1 CONTROL and both mixed-N CONTROLs did not
# trip, so those layouts stay byte-identical to the C5 family as measured).
_PS1_SWAP = ("50", "l1g8_hdr16")
# The OLD layouts' measured trip numbers (pre-existing 0.5.2 OC-8), the
# reference-engine "Gate FAIL (layered): total energy ratio" values from
# runs/s35_front/gate-logs/c5f1_s35.log (the same values in
# c5f1_gputests.log and runs/s35_front/c5_diag/, identical with the switch OFF
# and on the 846e1e4 code per RULINGS 2026-11-25):
#   hdr50_l1g2   lens 35 CONTROL 0.5807 | lens 50 CONTROL 0.5419
#   hdr100_l1g2  lens 35 CONTROL 0.4693 | lens 50 CONTROL 0.4204
#   hdr1000_l1g2 lens 35 CONTROL 0.3035 | lens 50 CONTROL 0.2397
#   l1g8_hdr16   lens 50 ps1 CONTROL    0.7980
_OC8_OLD_LAYERED_TRIPS = {
    ("35", "hdr50_l1g2"): 0.5807,
    ("35", "hdr100_l1g2"): 0.4693,
    ("35", "hdr1000_l1g2"): 0.3035,
    ("50", "hdr50_l1g2"): 0.5419,
    ("50", "hdr100_l1g2"): 0.4204,
    ("50", "hdr1000_l1g2"): 0.2397,
}
_OC8_OLD_PS1_TRIPS = {("50", "l1g8_hdr16"): 0.7980}

# ---------------------------------------------------------------------------
# RULINGS 2026-11-25 (C5 stress) rule (3): OB-16, peak bright stamp in the
# front scatter. Quote: "With the switch ON, the non-default ``peak`` stamp
# (k/max(k)) in the scatter raises front-light energy 119x to 377x, and the
# float64 truth reproduces it. The default L1 stamp is fine. The gate stays,
# and these rows are recorded as expected Gate FAILs, with numbers."
# OB-16 ruling A (user 2026-12-02, RULINGS STOP-EYE item 7): the peak stamp is
# now REFUSED up front when the front pass runs (render() raises the one-line
# ValueError summicron.render._resolve.PEAK_FRONT_REFUSAL before any gather),
# so these FRONT rows assert that refusal on the reference and the engine
# instead of the energy Gate FAIL. The gate itself is unchanged. Recorded
# ratios of the old Gate FAIL (runs/s35_front/gate-logs/c5f1_s35.log):
#   peak_hdr8 lens 35 119.4675 | peak_hdr50 lens 35 376.9508
#   peak_hdr8 lens 50 298.3957 | peak_hdr50 lens 50 946.0723
#   ldr_peak_patch41 lens 50 197.7531 | lens50_ldr_peak_dense lens 50 156.2842
#   ldr_peak_patch41 lens 35: CONTROL ratio 1.61, never a raise (before the
#   refusal); it now refuses like the others.
# The matching CONTROL rows (no front pixel) are unchanged. Never disable or
# loosen the gate.
_OB16_FRONT_ROWS = {
    ("35", "peak_hdr8"),
    ("35", "peak_hdr50"),
    ("35", "ldr_peak_patch41"),
    ("50", "peak_hdr8"),
    ("50", "peak_hdr50"),
    ("50", "ldr_peak_patch41"),
    ("50", "lens50_ldr_peak_dense"),
}

# Engine switch-OFF-vs-ON control identity tolerance (the standing rule:
# "Bit-identity only for the reference engine against its own switch-OFF
# render" — the engine leg is the frozen metric with this absolute ceiling,
# inside the 0.5.2 tiled ceiling "tiled max e <= 1e-5"; the diff count is
# printed).
_CONTROL_ENGINE_MAX_E = 1e-6

# C1 step-0b (Q12d) numbers, verbatim from
# runs/s35_front/gate-logs/tierC/c1-q12d.log (max p99.9 ratio over the three
# gains, per lens and region). The test PARSES the log when present; these
# are the recorded fallback, never re-measured here (the C1 run measured the
# 0.5.2 gather-level code).
_C1_0B_LOG = ROOT / "runs/s35_front/gate-logs/tierC/c1-q12d.log"
_C1_0B_RECORDED = {
    "35": {"full": 1.03, "edge": 1.39},
    "50": {"full": 1.32, "edge": 2.47},
}


# ---------------------------------------------------------------------------
# tree assertion + real v2 tensors (loaded only through tensor_path-style
# loading of the gitignored v2 files, never rebuilt)
# ---------------------------------------------------------------------------

def _assert_tree():
    """Every script/test in the round asserts the tree before touching the
    product or a v2 tensor."""
    assert summicron.__file__ is not None
    assert summicron.__file__.startswith(TREE + "/"), (
        f"wrong tree: summicron loaded from {summicron.__file__}")


_V2_CACHE: dict = {}


def _v2(lens):
    """The real v2 tensor of one lens via the committed manifest (the C2/C3
    loader pattern); skip with a printed reason where absent. Callers get a
    read-only shared dict — copy it (``dict(t)``) before per-scene edits."""
    if lens in _V2_CACHE:
        return _V2_CACHE[lens]
    _assert_tree()
    v2_dir = ROOT / "runs" / "s35_front" / "tensors" / "v2"
    man = (ROOT / "doc/plan/phase2/section35_front-focus-053"
           / "tensors-v2-manifest.json")
    if not (v2_dir.exists() and man.exists()):
        pytest.skip(f"real v2 tensors for lens {lens} not present "
                    "(workflow-provided, gitignored)")
    entry = json.loads(man.read_text())["lenses"][lens]
    p = v2_dir / entry["file"]
    if not p.exists():
        pytest.skip(f"real v2 tensor {p.name} not present")
    t = convolve.load_tensor(p)
    _V2_CACHE[lens] = t
    return t


def _need_gpu():
    from summicron.render import _engine_gpu
    reason = _engine_gpu.availability()
    if reason is not None:
        pytest.skip(f"gpu engine unavailable on this machine: {reason}")


# ---------------------------------------------------------------------------
# the stress scenes (front family + back control rows)
# ---------------------------------------------------------------------------

def _scaled_k(kbox, ps):
    return max(3, int(round(kbox * ps)) | 1) if ps < 0.95 else int(kbox)


def _z_at(focus, dp, *, behind, cap):
    """Front z at +dp D, or the BACK control z at the same |dp| (the tensor's
    back cap applied — the caller labels the row ``capped``)."""
    d = min(dp, cap) if behind else dp
    denom = (1.0 / focus - d) if behind else (1.0 / focus + d)
    return np.float32(1.0 / denom)


def _is_swapped(lens, name, scale):
    """RULINGS 2026-11-25 (C5 stress) rule (2): the rows swapped for the
    energy-conserving depth layout (BOTH twins, so FRONT and CONTROL keep the
    ruled "same layout at back depth" pairing and the rule-(2) max() compares
    a FRONT row against its own scene's CONTROL ratio)."""
    return (name in _SWAPPED_ROWS
            or (scale == "ps1" and (lens, name) == _PS1_SWAP))


def _stress_scene(lens, name, scale, *, control):
    """One stress case with the lights in front (or its back-control twin).
    Returns a scene dict with the tensor, float32 image (sRGB for the LDR
    row, extended-linear for the HDR rows), depth, front mask, the render
    options and the light metadata used by the precondition tests.

    Rule-(2) swap (RULINGS 2026-11-25): the CONTROL rows of these layouts
    tripped the reference layered-energy gate — pre-existing 0.5.2 OC-8, the
    back gather does not spread isolated defocused-light energy onto sharp
    neighbours (old trip numbers: _OC8_OLD_LAYERED_TRIPS and
    _OC8_OLD_PS1_TRIPS, measured in
    runs/s35_front/gate-logs/c5f1_s35.log). The row (both twins) is swapped
    for an energy-conserving depth layout at the SAME amplitudes (<= 1000x)
    and the same stamp gain: every defocused light (the chart lights, the 5x5
    light over the subject, the single-pixel corner light) gets a depth-only
    same-depth halo block larger than the back kernel footprint at that
    depth, so the light sits inside a region of equal depth instead of next
    to sharp pixels. Amplitudes, positions and |dD| are untouched; the gate
    is untouched (the reference must pass it on its own)."""
    (h, w), ps_target = SCALES[scale]
    t = _v2(lens)
    t = dict(t)
    t["corpus_ref_long_edge"] = np.int64(
        int(round(max(h, w) / ps_target)))
    amp, gain, patch = STRESS_FRONT[name]
    hdr = amp > 1.5
    focus = float(t["object_distances_m"][0])
    od_b = np.asarray(t["object_distances_m"], dtype=np.float64)
    cap = max(0.0, 1.0 / focus - 1.0 / float(od_b[-1]))   # ~1.379 D (Q13 i)
    n_lights = 24 if name == "lens50_ldr_peak_dense" else 16

    swapped = _is_swapped(lens, name, scale)
    halo_side = 0
    if swapped:
        # halo side > the back kernel footprint at that depth (the scaled
        # back K; identical for every back node of the scene)
        halo_side = _scaled_k(int(t["kernels"].shape[2]), ps_target) + 16

    img, _chart_depth, lights = build_chart(h, w, amp, n_lights=n_lights,
                                            tensor=t)
    depth = np.full((h, w), focus, dtype=np.float32)      # sharp back view
    meta = []

    def stamp(y, x, size, z, zone, dp):
        y0 = max(0, min(y, h - 1) - size // 2)
        x0 = max(0, min(x, w - 1) - size // 2)
        y0 = min(y0, h - size)
        x0 = min(x0, w - size)
        img[y0:y0 + size, x0:x0 + size] = amp
        depth[y0:y0 + size, x0:x0 + size] = z
        meta.append(dict(zone=zone, y=y, x=x, dp=dp))

    def halo(y, x, z):
        """The energy-conserving same-depth depth-only block of rule (2):
        clipped into the frame, image values untouched."""
        if not swapped:
            return
        s = min(halo_side, h, w)
        y0 = max(0, min(y - s // 2, h - s))
        x0 = max(0, min(x - s // 2, w - s))
        depth[y0:y0 + s, x0:x0 + s] = z

    # chart lights alternating +1.0 / +2.0 D (41x41 patches for the LDR
    # peak-patch row, exactly the s33 patch-41 idiom)
    for i, lt in enumerate(lights):
        dp = 1.0 if i % 2 == 0 else 2.0
        z_c = _z_at(focus, dp, behind=control, cap=cap)
        stamp(lt["y"], lt["x"], 41 if patch else 3, z_c, "chart", dp)
        halo(lt["y"], lt["x"], z_c)
    # one FRONT PLANE (a dense rectangle at +1.0 D)
    py, px = h // 5, (3 * w) // 5
    depth[py:py + h // 6, px:px + w // 5] = \
        _z_at(focus, 1.0, behind=control, cap=cap)
    meta.append(dict(zone="plane", y=py + h // 12, x=px + w // 10, dp=1.0))
    # a bright SHARP SUBJECT patch at the focus anchor, with a 5x5 front
    # light at +2.0 D OVER it (ruling: one front light over the subject)
    sy, sx = h // 2, w // 2
    img[sy - 20:sy + 20, sx - 26:sx + 26] = min(amp, 0.9)
    z_s = _z_at(focus, 2.0, behind=control, cap=cap)
    stamp(sy, sx, 5, z_s, "subject", 2.0)
    halo(sy, sx, z_s)
    # the Q12d corner light: exactly the pixel (H-4, 4) at +2.0 D
    img[h - 4, 4] = amp
    z_k = _z_at(focus, 2.0, behind=control, cap=cap)
    depth[h - 4, 4] = z_k
    meta.append(dict(zone="corner", y=h - 4, x=4, dp=2.0))
    halo(h - 4, 4, z_k)

    mask = depth < np.float32(focus - 1e-9)
    capped = bool(control and any(
        m["dp"] > cap for m in meta if m["zone"] in
        ("chart", "plane", "subject", "corner")))
    return dict(t=t, img=img.astype(np.float32), depth=depth, mask=mask,
                gain=gain, hdr=hdr, name=name, lens=lens, scale=scale,
                control=control, meta=meta, capped=capped, h=h, w=w,
                focus=focus, ps_target=ps_target, swapped=swapped)


_SCENES: dict = {}
_REF_RENDERS: dict = {}
_ENGINE_RENDERS: dict = {}
_TRUTHS: dict = {}
_REF_OFF_RENDERS: dict = {}
_ENGINE_OFF_RENDERS: dict = {}
_GATHER_RATIOS: dict = {}


def _scene(lens, name, scale, control):
    key = (lens, name, scale, control)
    if key not in _SCENES:
        _SCENES[key] = _stress_scene(lens, name, scale, control=control)
    return _SCENES[key]


def _render_kwargs(sc, *, front_on):
    """The convolve.render kwargs of one row. The switch-OFF render is the
    same call with front_focus=False, front_mask=None (the proven 0.5.2
    identity, RULINGS 2026-11-25)."""
    kw = dict(
        hdr_source="macos" if sc["hdr"] else "none",
        bright_thresh=BRIGHT_THRESH,
        bright_stamp_gain=sc["gain"],
        occlusion_compositing="off")
    if front_on:
        kw.update(front_focus=True, front_mask=sc["mask"])
    else:
        kw.update(front_focus=False, front_mask=None)
    return kw


def _render(engine, sc):
    """One convolve.render of the scene (engine and reference come from the
    product directly, so the composite and the §2.6 gates run). A reference
    gate raise is OC-8 (reported with numbers, never dropped); an engine
    raise where the reference passed is a STOP with numbers. OB-16 rows never
    reach this function (their raise is expected — see _assert_ob16_row)."""
    lines = []
    stats = {}
    tag = (f"{sc['name']} lens {sc['lens']} {sc['scale']}"
           f" {'CONTROL' if sc['control'] else 'FRONT'}")
    with contextlib.redirect_stdout(io.StringIO()):
        try:
            _u8, lin = convolve.render(
                sc["img"], dict(sc["t"]), depth_m=sc["depth"],
                engine=engine, on_progress=lines.append, stats=stats,
                **_render_kwargs(sc, front_on=True))
        except RuntimeError as exc:
            if engine == "reference":
                pytest.fail(f"OC-8 (C5): reference render-gate raise on "
                            f"{tag}: {exc}")
            pytest.fail(f"STOP (C5): {engine} render-gate raise on {tag} "
                        f"(the reference passed): {exc}")
    return lin, lines, stats


def _render_switch_off(engine, sc):
    """The switch-OFF render of one row (front_focus=False, front_mask=None;
    the same other args). Used for the CONTROL byte-equality of rule (1);
    kept in its own cache, never the ON cache."""
    lines = []
    stats = {}
    with contextlib.redirect_stdout(io.StringIO()):
        _u8, lin = convolve.render(
            sc["img"], dict(sc["t"]), depth_m=sc["depth"],
            engine=engine, on_progress=lines.append, stats=stats,
            **_render_kwargs(sc, front_on=False))
    return lin


def _reference(sc):
    key = (sc["lens"], sc["name"], sc["scale"], sc["control"])
    if key not in _REF_RENDERS:
        _REF_RENDERS[key] = _render("reference", sc)
    return _REF_RENDERS[key]


def _reference_off(sc):
    key = (sc["lens"], sc["name"], sc["scale"], sc["control"])
    if key not in _REF_OFF_RENDERS:
        _REF_OFF_RENDERS[key] = _render_switch_off("reference", sc)
    return _REF_OFF_RENDERS[key]


def _engine_render(engine, sc):
    key = (engine, sc["lens"], sc["name"], sc["scale"], sc["control"])
    if key not in _ENGINE_RENDERS:
        _ENGINE_RENDERS[key] = _render(engine, sc)
    return _ENGINE_RENDERS[key]


def _engine_render_off(engine, sc):
    key = (engine, sc["lens"], sc["name"], sc["scale"], sc["control"])
    if key not in _ENGINE_OFF_RENDERS:
        _ENGINE_OFF_RENDERS[key] = _render_switch_off(engine, sc)
    return _ENGINE_OFF_RENDERS[key]


def _truth(sc):
    key = (sc["lens"], sc["name"], sc["scale"], sc["control"])
    if key not in _TRUTHS:
        _TRUTHS[key] = truth_front_render(
            sc["img"], dict(sc["t"]), depth_m=sc["depth"],
            front_mask=sc["mask"],
            hdr_source="macos" if sc["hdr"] else "none",
            bright_thresh=BRIGHT_THRESH, bright_stamp_gain=sc["gain"])
    return _TRUTHS[key]


# ---------------------------------------------------------------------------
# G-C9 metric: the p99.9 ratio vs the SAME float64 truth; per-pixel max
# reported (same e-arithmetic and _FLOOR as tests/fixtures/truth.py:93-114)
# ---------------------------------------------------------------------------

def _err(x, truth_arr, mask):
    t = truth_arr if mask is None else truth_arr[mask]
    v = x if mask is None else x[mask]
    e = np.abs(v.astype(np.float64) - t) / np.maximum(t, 1.0)
    return float(e.max()), float(np.percentile(e, 99.9))


def front_stress_ratio(truth, ref, got):
    """``{region: {'ref': (max, p999), 'eng': (max, p999),
    'ratio': (max, p999)}}`` over full frame and field-edge annulus,
    e = |d| / max(truth, 1) in the linear domain (the frozen metric)."""
    truth = np.asarray(truth, dtype=np.float64)
    h, w = truth.shape[:2]
    out = {}
    for reg, mask in (("full", None), ("edge", tol.annulus_mask(h, w))):
        r = _err(ref, truth, mask)
        g = _err(got, truth, mask)
        out[reg] = dict(ref=r, eng=g,
                        ratio=tuple(g[i] / max(r[i], _FLOOR) for i in (0, 1)))
    return out


def format_ratio(res):
    return "; ".join(
        f"{reg}: ref(max,p99.9)=({v['ref'][0]:.3g},{v['ref'][1]:.3g}) "
        f"eng=({v['eng'][0]:.3g},{v['eng'][1]:.3g}) "
        f"ratio=({v['ratio'][0]:.3g},{v['ratio'][1]:.3g})"
        for reg, v in res.items())


def assert_front_stress(truth, ref, got, what, *, ceiling=None, limits=None):
    """The HARD G-C9 gate: p99.9 ratio <= ceiling (or, per RULINGS 2026-11-25
    rule (2), <= the per-region ``limits`` — max(base ceiling, the same
    scene's CONTROL ratio, the 0.5.2 gather-level ratio)), full frame AND the
    field-edge annulus. The per-pixel max (absolute e and its ratio) is
    REPORTED (printed above), never gated (s33 final rule 2026-11-13 r3).
    Obligation (b): a synthetic ``truth + k*(ref - truth)`` output fails
    this function at k=2 (tiled) / k=8 (gpu) and passes at k=1. Default
    behaviour (ceiling given, limits None) is unchanged."""
    res = front_stress_ratio(truth, ref, got)
    if limits is None:
        if ceiling is None:
            raise TypeError("assert_front_stress needs ceiling or limits")
        limits = {reg: float(ceiling) for reg in res}
    print(f"[s35-front-stress] {what} (hard ceiling: p99.9 ratio "
          f"full={limits['full']:.3g} edge={limits['edge']:.3g})\n"
          f"  vs truth: {format_ratio(res)}")
    for reg, v in res.items():
        assert v["ratio"][1] <= limits[reg], (
            f"{what}: {reg} p99.9 ratio {v['ratio'][1]:.3g} > "
            f"{limits[reg]:.3g}: {format_ratio(res)}")
    return res


def _gather_level_ratios(lens):
    """The 0.5.2 GATHER-level p99.9 ratio of one lens, measured in this test
    on this code with the existing helpers, exactly as
    test_sensitivity_control_vs_gather_level does it (``_gather_kwargs``,
    ``_run_ref``, ``_run_tiled``, ``tests.fixtures.truth.stress_ratio``) on
    the l1g8_hdr16 small control layout (RULINGS 2026-11-25 rule (2): "the
    0.5.2 gather-level ratio for that lens and region as measured on the same
    code"). Cached per lens."""
    if lens in _GATHER_RATIOS:
        return dict(_GATHER_RATIOS[lens])
    sc_c = _scene(lens, "l1g8_hdr16", "small", control=True)
    kw = _gather_kwargs(sc_c["img"], sc_c["depth"], K=67, thresh=0.5,
                        bright_stamp_gain=sc_c["gain"], lens=lens,
                        tensor=dict(sc_c["t"]))
    ref5, _r = _run_ref(kw)
    got5, _g = _run_tiled(kw)
    gres = gather_stress_ratio(kw, ref5, got5)
    out = {reg: float(gres[reg]["ratio"][1]) for reg in ("full", "edge")}
    _GATHER_RATIOS[lens] = dict(out)
    return out


def _assert_control_preconditions(sc, stats, lines):
    assert not sc["mask"].any(), "the control scene must have no front pixel"
    aa = stats.get("acc_alpha")
    assert aa is not None, "reference render produced no acc_alpha"
    assert float(np.min(aa)) >= 0.02, (
        f"{sc['name']} control: holes in the back view "
        f"(acc_alpha min {float(np.min(aa)):.3g} < 0.02)")
    assert not [ln for ln in lines if "front-pass:" in ln], \
        "the control must not run the front pass"


def _assert_control_row(engine, sc):
    """G-C9 rule (1) (RULINGS 2026-11-25): a CONTROL row is REPORTED with its
    p99.9 ratio and asserted only to equal its own switch-OFF render — the
    reference byte-for-byte (np.array_equal, the proven 0.5.2 identity) and
    the engine under test against its own switch-OFF render within the
    frozen-metric tolerance _CONTROL_ENGINE_MAX_E (bit-identity is reserved
    for the reference engine by the standing rules). The CONTROL p99.9 ratio
    is never gated. Returns the ratio result for the FRONT limit of rule
    (2)."""
    ref_on, lines_c, stats_c = _reference(sc)
    eng_on, _lc, _sc = _engine_render(engine, sc)
    _assert_control_preconditions(sc, stats_c, lines_c)
    tag = (f"{engine} {sc['name']} lens {sc['lens']} {sc['scale']} CONTROL")
    if sc["capped"]:
        tag += " (capped at the tensor's back node)"
    if sc["swapped"]:
        old = (_OC8_OLD_LAYERED_TRIPS if sc["scale"] == "small"
               else _OC8_OLD_PS1_TRIPS).get((sc["lens"], sc["name"]))
        print(f"[s35-front-stress] {tag}: energy-conserving layout swap "
              f"(RULINGS 2026-11-25 rule (2)); the old layout tripped the "
              f"reference layered-energy gate at {old} (pre-existing 0.5.2 "
              f"OC-8)")
    ref_off = _reference_off(sc)
    assert np.array_equal(ref_on, ref_off), (
        f"STOP (G-C9 rule (1)): the reference CONTROL render with the switch "
        f"ON is not byte-identical to its own switch-OFF render "
        f"(RULINGS 2026-11-25: 'The control rows are byte-equal between "
        f"switch OFF and ON'): {tag}")
    eng_off = _engine_render_off(engine, sc)
    e = (np.abs(eng_on.astype(np.float64) - eng_off.astype(np.float64))
         / np.maximum(np.abs(eng_off.astype(np.float64)), 1.0))
    nz = int(np.count_nonzero(e))
    print(f"[s35-front-stress] {tag}: engine switch-ON vs its own "
          f"switch-OFF render: max e {float(e.max()):.3g}, {nz} nonzero "
          f"px (the reference leg is asserted byte-for-byte)")
    assert float(e.max()) <= _CONTROL_ENGINE_MAX_E, (
        f"STOP (G-C9 rule (1)): the {engine} CONTROL render with the switch "
        f"ON differs from its own switch-OFF render (max e "
        f"{float(e.max()):.3g} > {_CONTROL_ENGINE_MAX_E:.3g}): {tag}")
    res_c = front_stress_ratio(_truth(sc), ref_on, eng_on)
    print(f"[s35-front-stress] {tag} (rule (1): p99.9 ratios REPORTED, "
          f"never gated)\n  vs truth: {format_ratio(res_c)}")
    return res_c


def _assert_ob16_row(engine, sc):
    """OB-16 ruling A (user 2026-12-02): with the switch ON, the peak stamp
    FRONT row is refused with the exact one-line ValueError, on the reference
    and on the engine under test, before any gather. Calls convolve.render
    directly (not _render, which turns a raise into a pytest.fail)."""
    from summicron.render._resolve import PEAK_FRONT_REFUSAL
    assert sc["mask"].any(), "an OB-16 row is a FRONT row: no front pixels"
    tag = (f"{sc['name']} lens {sc['lens']} {sc['scale']} FRONT")
    for eng in ("reference", engine):
        with pytest.raises(ValueError) as ei:
            with contextlib.redirect_stdout(io.StringIO()):
                convolve.render(sc["img"], dict(sc["t"]),
                                depth_m=sc["depth"], engine=eng,
                                on_progress=lambda _s: None,
                                **_render_kwargs(sc, front_on=True))
        assert str(ei.value) == PEAK_FRONT_REFUSAL, (eng, tag, str(ei.value))
        print(f"[s35-front-stress] OB-16 {eng} {tag}: refused with the "
              f"peak-front ValueError (ruling A, 2026-12-02)")


def _assert_front_preconditions(sc, stats, lines):
    """Obligation (d): hole-free back view (truth_gather's domain), front
    pixels present, the front rows ran (active_front_slabs >= 1)."""
    assert sc["mask"].any(), f"{sc['name']}: the scene has no front pixels"
    aa = stats.get("acc_alpha")
    assert aa is not None, "reference render produced no acc_alpha"
    assert float(np.min(aa)) >= 0.02, (
        f"{sc['name']}: the back view has holes "
        f"(acc_alpha min {float(np.min(aa)):.3g} < 0.02)")
    fp = [ln for ln in lines if "front-pass:" in ln]
    assert fp, f"{sc['name']}: no front-pass line — the front rows did not run"
    m = re.search(r"active_front_slabs=(\d+)/", fp[0])
    assert m and int(m.group(1)) >= 1, fp


# ---------------------------------------------------------------------------
# FAST — obligation (b): planted errors on synthetic arrays (the SAME assert
# function the render rows use); no render, no tensor.
# ---------------------------------------------------------------------------

def _planted_arrays(seed=7):
    rng = np.random.default_rng(seed)
    truth = 1.0 + rng.uniform(0.0, 1.0, (64, 80, 3))
    err = (rng.uniform(1e-7, 5e-5, (64, 80, 3))
           * rng.choice([-1.0, 1.0], (64, 80, 3)))
    ref = truth + err
    return truth, ref


def test_planted_k2_fails_tiled_rule():
    """Obligation (b): truth + 2*(ref-truth) FAILS the tiled G-C9 rule
    (ratio 2 > 1.5); k = 1 PASSES (ratio 1)."""
    truth, ref = _planted_arrays()
    assert_front_stress(truth, ref, ref.copy(), "planted k=1",
                        ceiling=TILED_RATIO_CEILING)
    got = truth + 2.0 * (ref - truth)
    with pytest.raises(AssertionError):
        assert_front_stress(truth, ref, got, "planted k=2",
                            ceiling=TILED_RATIO_CEILING)


def test_planted_k8_fails_gpu_rule():
    """Obligation (b): truth + 8*(ref-truth) FAILS the gpu G-C9 rule
    (ratio 8 > 7); k = 1 PASSES."""
    truth, ref = _planted_arrays(seed=8)
    assert_front_stress(truth, ref, ref.copy(), "planted k=1 gpu",
                        ceiling=GPU_RATIO_CEILING)
    got = truth + 8.0 * (ref - truth)
    with pytest.raises(AssertionError):
        assert_front_stress(truth, ref, got, "planted k=8",
                            ceiling=GPU_RATIO_CEILING)


def test_planted_k1_passes_both_rules():
    """Obligation (b), k=1: the engine output equal to the reference passes
    BOTH rules with the p99.9 ratio exactly 1 (non-vacuously: the reference
    carries a planted nonzero error)."""
    truth, ref = _planted_arrays(seed=9)
    for ceil_ in (TILED_RATIO_CEILING, GPU_RATIO_CEILING):
        res = assert_front_stress(truth, ref, ref.copy(),
                                  f"planted k=1 (ceiling {ceil_})",
                                  ceiling=ceil_)
        for reg in ("full", "edge"):
            assert res[reg]["ratio"][1] == pytest.approx(1.0)
            assert res[reg]["ref"][0] > 0.0      # not vacuous


# ---------------------------------------------------------------------------
# FAST — assert-function behaviour (the ratio rule reports the per-pixel
# max but only the p99.9 ratio is hard).
# ---------------------------------------------------------------------------

def test_sensitivity_assert_function_reports_max_not_gated():
    """The per-pixel max (absolute and its ratio) is REPORTED, not gated:
    a single huge spike leaves the p99.9 ratio under the ceiling and must
    pass, while appearing in the reported maxima."""
    truth, ref = _planted_arrays(seed=10)
    got = ref.copy()
    got[3, 5, 0] = truth[3, 5, 0] + 1e6
    res = assert_front_stress(truth, ref, got, "spike row",
                              ceiling=TILED_RATIO_CEILING)
    assert set(res) == {"full", "edge"}
    for reg in ("full", "edge"):
        assert len(res[reg]["ratio"]) == 2
        assert res[reg]["ratio"][1] <= TILED_RATIO_CEILING
    assert res["full"]["eng"][0] > 1e3           # max reported (not gated)


def test_sensitivity_assert_function_floor_guards_division():
    """A perfect reference (zero error) cannot divide by zero: the _FLOOR
    guard behaves like tests/fixtures/truth.py:113 (a pass with zero engine
    error; a raise with any engine error above the floor-scaled ceiling)."""
    rng = np.random.default_rng(11)
    truth = 1.0 + rng.uniform(0.0, 1.0, (48, 64, 3))
    assert_front_stress(truth, truth.copy(), truth.copy(), "perfect",
                        ceiling=TILED_RATIO_CEILING)
    bad = truth.copy()
    bad[10, 10:20, 1] += 10.0
    with pytest.raises(AssertionError):
        assert_front_stress(truth, truth.copy(), bad, "engine-only error",
                            ceiling=TILED_RATIO_CEILING)


# ---------------------------------------------------------------------------
# FAST — obligation (d) on the scene builders (no render): the stress-family
# conditions the spec demands of every case.
# ---------------------------------------------------------------------------

def _rows():
    out = []
    for lens in ("35", "50"):
        for name in STRESS_FRONT:
            only = LENS_ONLY.get(name)
            if only and lens not in only:
                continue
            out.append(pytest.param(lens, name, id=f"lens{lens}-{name}"))
    return out


@pytest.mark.parametrize("lens,name", _rows())
def test_precond_stress_scene_builders(lens, name):
    """Every front case: front pixels present; the lights are at +1.0/+2.0 D
    only; a corner light EXACTLY at (H-4, 4); a front light over the sharp
    subject; a front plane; at least one light in the annulus rf > 0.8.
    Every control: the same layout with NO front pixel, all light depths
    behind the focus anchor (a rule-(2) swapped row adds its same-depth halos
    in both twins — only at the light's own depth, so the FRONT mask pixels
    stay at +1.0/+2.0 D and the CONTROL keeps no front pixel)."""
    sc_f = _scene(lens, name, "small", control=False)
    sc_c = _scene(lens, name, "small", control=True)
    h, w, focus = sc_f["h"], sc_f["w"], sc_f["focus"]
    assert sc_f["mask"].any()
    assert not sc_c["mask"].any()
    zones = {m["zone"] for m in sc_f["meta"]}
    assert {"chart", "plane", "subject", "corner"} <= zones, zones
    assert sc_f["mask"][h - 4, 4], "no front light at the corner (H-4, 4)"
    z1 = float(_z_at(focus, 1.0, behind=False, cap=0.0))
    z2 = float(_z_at(focus, 2.0, behind=False, cap=0.0))
    zf = sc_f["depth"][sc_f["mask"]]
    assert np.all((np.isclose(zf, z1, rtol=1e-6)
                   | np.isclose(zf, z2, rtol=1e-6))), (
        "front lights/plane must sit at +1.0 or +2.0 D only")
    cy, cx = (h - 1) / 2.0, (w - 1) / 2.0
    hd = float(np.hypot(cy, cx))
    ann = [m for m in sc_f["meta"]
           if np.hypot(m["y"] - cy, m["x"] - cx) / hd > 0.8]
    assert ann, "no stress light in the field-edge annulus (rf > 0.8)"
    # the depth map is float32: compare against float32(focus) — the value
    # the builder's mask threshold ``float32(focus - 1e-9)`` rounds to
    # (float32 cannot represent focus - 1e-9; comparing against the float64
    # 0.699999999 would trip the background pixels sitting AT focus).
    zc = sc_c["depth"]
    assert float(np.min(zc)) >= float(np.float32(focus)), \
        "control has a front pixel"


def test_precond_control_row_cap_is_honoured():
    """The control uses the same |dD|; where the tensor's back cap (~1.379 D,
    Q13 i) applies the row is labelled ``capped`` and the +2.0 D features sit
    exactly at the cap, not nearer than the farthest back node."""
    sc_c = _scene("35", "l1g8_hdr16", "small", control=True)
    focus = sc_c["focus"]
    od_b = np.asarray(sc_c["t"]["object_distances_m"], dtype=np.float64)
    cap = max(0.0, 1.0 / focus - 1.0 / float(od_b[-1]))
    assert sc_c["capped"], "+2.0 D exceeds the back cap -> must be labelled"
    z_far = float(1.0 / (1.0 / focus - cap))
    dmax = float(np.max(sc_c["depth"]))
    assert dmax == pytest.approx(z_far, rel=1e-6)
    # the ruled 1.379 D back cap (Q13 i) is a tensor fact: printed, the gate
    # is that the control sits AT the cap (above), not nearer than od[-1].
    print(f"[c5-precond] lens 35 tensor back cap |dD|max = {cap:.6g} D "
          f"(od[-1] = {float(od_b[-1]):.6g} m)")


def test_precond_ob16_and_swap_row_sets():
    """The rule-(2)/(3) row sets of RULINGS 2026-11-25 (no render): every
    OB-16 FRONT row is a peak-stamp row (bright_stamp_gain None); the
    swapped rows keep the s33 amplitudes (50 / 100 / 1000, and 16 for the
    ps1 row — never reduced) and every swapped layout has a recorded
    pre-existing 0.5.2 OC-8 trip number."""
    for lens, name in _OB16_FRONT_ROWS:
        assert STRESS_FRONT[name][1] is None, (
            f"OB-16 row {lens}/{name} must run under the peak stamp")
    assert _OB16_FRONT_ROWS == {
        ("35", "peak_hdr8"), ("35", "peak_hdr50"),
        ("35", "ldr_peak_patch41"),
        ("50", "peak_hdr8"), ("50", "peak_hdr50"),
        ("50", "ldr_peak_patch41"), ("50", "lens50_ldr_peak_dense")}
    for (lens, name), trip in _OC8_OLD_LAYERED_TRIPS.items():
        assert name in _SWAPPED_ROWS
        assert STRESS_FRONT[name][0] in (50.0, 100.0, 1000.0)
        assert 0.0 < trip < 0.85, (
            f"recorded pre-existing OC-8 trip {trip} must be a below-floor "
            f"layered-gate number ({lens}/{name})")
    for (lens, name), trip in _OC8_OLD_PS1_TRIPS.items():
        assert (lens, name) == _PS1_SWAP and 0.0 < trip < 0.85
    assert not _is_swapped("35", "l1g8_hdr16", "ps1")
    assert _is_swapped("50", "l1g8_hdr16", "ps1")
    assert not _is_swapped("50", "l1g8_hdr16", "small")
    assert not _is_swapped("50", "l1g8_hdr16", "mixed")
    for lens in ("35", "50"):
        assert _is_swapped(lens, "hdr50_l1g2", "small")
        assert _is_swapped(lens, "hdr100_l1g2", "small")
        assert _is_swapped(lens, "hdr1000_l1g2", "small")


def test_precond_summicron_tree():
    """Every render leg of this package runs on the s35 worktree only."""
    _assert_tree()
    assert summicron.__file__.startswith(TREE + "/")


# ---------------------------------------------------------------------------
# render-level rows (obligations (d) enforced per row; G-C9 gated per the
# RULINGS 2026-11-25 max() rule) — tiled and gpu
# ---------------------------------------------------------------------------

def _run_stress_row(engine, base_ceiling, name, lens, scale):
    """One stress case, both rows, G-C9 per RULINGS 2026-11-25 (C5 stress):

    (1) the CONTROL row is asserted only byte-equal to its own switch-OFF
        render (_assert_control_row); its p99.9 ratios are printed, not
        gated;
    (2) the FRONT row passes at the per-region limit
        max(base_ceiling, the same scene's CONTROL ratio, the 0.5.2
        gather-level ratio for this lens/region measured in this test on this
        code) — every number printed;
    (3) the OB-16 peak-stamp FRONT rows assert the peak-front refusal
        (ValueError) instead (_assert_ob16_row)."""
    sc_c = _scene(lens, name, scale, control=True)
    res_c = _assert_control_row(engine, sc_c)

    sc_f = _scene(lens, name, scale, control=False)
    if (lens, name) in _OB16_FRONT_ROWS:
        _assert_ob16_row(engine, sc_f)
        return
    ref_f, lines_f, stats_f = _reference(sc_f)
    eng_f, _lf, _sf = _engine_render(engine, sc_f)
    _assert_front_preconditions(sc_f, stats_f, lines_f)
    gather = _gather_level_ratios(lens)
    limits = {}
    for reg in ("full", "edge"):
        limits[reg] = max(base_ceiling, res_c[reg]["ratio"][1], gather[reg])
    what = f"{engine} {name} lens {lens} {scale} FRONT"
    for reg in ("full", "edge"):
        print(f"[s35-front-stress] {what}: {reg} per-region ceiling "
              f"max(base {base_ceiling}, same-scene CONTROL "
              f"{res_c[reg]['ratio'][1]:.3g}, 0.5.2 gather-level "
              f"{gather[reg]:.3g}) = {limits[reg]:.3g}")
    assert_front_stress(_truth(sc_f), ref_f, eng_f, what, limits=limits)


@pytest.mark.slow
@pytest.mark.parametrize("lens,name", _rows())
def test_stress_family_front_layers_tiled(lens, name):
    """G-C9, tiled: the FRONT row within the per-region max() limit
    (floor 1.5, RULINGS 2026-11-25 rule (2)) vs the float64 end-to-end truth,
    full frame and the field-edge annulus; its CONTROL row asserted only
    byte-equal to its own switch-OFF render with the ratio printed (rule
    (1)); the OB-16 peak rows assert the peak-front refusal
    (ValueError, exact PEAK_FRONT_REFUSAL text; rule (3)); per-pixel maxima printed; preconditions (d) asserted."""
    _run_stress_row("tiled", TILED_RATIO_CEILING, name, lens, "small")


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("lens,name", _rows())
def test_stress_family_front_layers_gpu(lens, name):
    """G-C9, gpu: the same rows with the gpu 7x rule kept as the floor of
    the per-region max() (user ruling 2026-11-14, RULINGS 2026-11-25 "gpu
    keeps its 7x rule on the same basis"); skipped with a printed reason
    where mlx is absent."""
    _need_gpu()
    _run_stress_row("gpu", GPU_RATIO_CEILING, name, lens, "small")


# ---------------------------------------------------------------------------
# the two ruled scale rows per lens: pix_scale 1.0 (K 251/243, N 512) and
# the mixed-N scale (front N 512, back N 324)
# ---------------------------------------------------------------------------

def _assert_small_scale(lens, sc):
    t = sc["t"]
    k_f = _scaled_k(int(t["front"]["box"]), PS_2048)
    k_b = _scaled_k(int(t["kernels"].shape[2]), PS_2048)
    assert k_f == (91 if lens == "35" else 87), k_f
    assert k_b == 67, k_b
    assert ts.tile_n_for_ksize(k_f) == 324 == ts.tile_n_for_ksize(k_b)


def _assert_ps1_scale(lens, sc):
    t = sc["t"]
    box_f = int(t["front"]["box"])
    assert box_f == (251 if lens == "35" else 243), box_f
    k_f = _scaled_k(box_f, 1.0)
    assert k_f == box_f and ts.tile_n_for_ksize(k_f) == 512, k_f


def _assert_mixed_scale(lens, sc):
    t = sc["t"]
    ps = 2600.0 / 5712.0
    k_f = _scaled_k(int(t["front"]["box"]), ps)
    k_b = _scaled_k(int(t["kernels"].shape[2]), ps)
    assert k_f > 99 and ts.tile_n_for_ksize(k_f) == 512, k_f
    assert k_b <= 99 and ts.tile_n_for_ksize(k_b) == 324, k_b


@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
def test_stress_scale_row_pix_scale_1_tiled(lens):
    """One row per lens at pix_scale 1.0 (front K 251 / 243, N = 512), the
    condition asserted from the tensor boxes; stress case l1g8_hdr16 with
    its control row at the G-C9 rule of RULINGS 2026-11-25 (the lens-50 ps1
    row is the rule-(2) swapped energy-conserving layout; pre-existing 0.5.2
    OC-8 trip 0.7980 recorded)."""
    sc = _scene(lens, "l1g8_hdr16", "ps1", control=False)
    _assert_ps1_scale(lens, sc)
    _run_stress_row("tiled", TILED_RATIO_CEILING, "l1g8_hdr16", lens, "ps1")


@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
def test_stress_scale_row_mixed_n_tiled(lens):
    """One row per lens at the mixed-N scale (long edge 2600 -> pix_scale
    0.4552): front K > 99 (N 512) with back K <= 99 (N 324) IN ONE render,
    asserted from the tensor boxes; tiled floor of the per-region max()."""
    sc = _scene(lens, "l1g8_hdr16", "mixed", control=False)
    _assert_mixed_scale(lens, sc)
    _run_stress_row("tiled", TILED_RATIO_CEILING, "l1g8_hdr16", lens, "mixed")


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("lens", ["35", "50"])
def test_stress_scale_row_pix_scale_1_gpu(lens):
    """The gpu mirror of the pix_scale-1.0 scale row with the gpu 7.0 floor
    of the per-region max()."""
    _need_gpu()
    sc = _scene(lens, "l1g8_hdr16", "ps1", control=False)
    _assert_ps1_scale(lens, sc)
    _run_stress_row("gpu", GPU_RATIO_CEILING, "l1g8_hdr16", lens, "ps1")


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("lens", ["35", "50"])
def test_stress_scale_row_mixed_n_gpu(lens):
    """The gpu mirror of the mixed-N scale row with the gpu 7.0 floor of the
    per-region max()."""
    _need_gpu()
    sc = _scene(lens, "l1g8_hdr16", "mixed", control=False)
    _assert_mixed_scale(lens, sc)
    _run_stress_row("gpu", GPU_RATIO_CEILING, "l1g8_hdr16", lens, "mixed")


# ---------------------------------------------------------------------------
# obligation (a): truth agreement on one NON-stress front case per lens
# (fg-type, L1 gain 2, LDR): reference-vs-truth p99.9 e <= 1e-6, else STOP
# ---------------------------------------------------------------------------

def _agreement_scene(lens):
    """A non-stress fg-type flat foreground (+1.0 D) with a bright block,
    LDR (sRGB in [0, 1]), L1 stamp gain 2, at the 2048-geometry scale by the
    C5 method (small frame, corpus_ref_long_edge)."""
    _assert_tree()
    t = _v2(lens)
    n = 256
    t = dict(t)
    t["corpus_ref_long_edge"] = np.int64(int(round(n / PS_2048)))
    focus = float(t["object_distances_m"][0])
    rng = np.random.default_rng(20261122)
    img = rng.uniform(0.05, 0.35, (n, n, 3)).astype(np.float32)
    img[64:112, 96:176] = np.float32(0.9)          # a bright block (HDR-ish
    img = np.clip(img, 0.0, 1.0)                    # LDR: <= 1.0)
    depth = np.full((n, n), focus, dtype=np.float32)
    depth[70:150, 40:220] = np.float32(1.0 / (1.0 / focus + 1.0))
    mask = depth < np.float32(focus - 1e-9)
    return dict(t=t, img=img, depth=depth, mask=mask, gain=2.0, hdr=False,
                name="agreement_fg", lens=lens, scale="small", control=False,
                meta=[], capped=False, h=n, w=n, focus=focus,
                ps_target=PS_2048, swapped=False)


@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
def test_sensitivity_truth_agreement(lens):
    """Obligation (a): on one NON-stress front case per lens the reference
    must agree with the float64 truth at p99.9 e <= 1e-6 (full frame AND the
    field-edge annulus). Above that the truth is not round-off-close to the
    model: STOP (the ceiling is never loosened)."""
    sc = _agreement_scene(lens)
    ref, lines, stats = _render("reference", sc)
    _assert_front_preconditions(sc, stats, lines)
    truth = truth_front_render(
        sc["img"], dict(sc["t"]), depth_m=sc["depth"], front_mask=sc["mask"],
        hdr_source="none", bright_thresh=BRIGHT_THRESH,
        bright_stamp_gain=sc["gain"])
    h, w = truth.shape[:2]
    for reg, m in (("full", None), ("edge", tol.annulus_mask(h, w))):
        mx, p999 = _err(ref, truth, m)
        print(f"[c5-sensitivity-a] truth agreement lens {lens} {reg}: "
              f"ref-vs-truth max e {mx:.3g} p99.9 {p999:.3g} (ceiling 1e-6)")
        assert p999 <= 1e-6, (
            f"STOP (obligation a): reference-vs-truth p99.9 e {p999:.3g} > "
            f"1e-6 on the {reg} region, lens {lens} — the truth is not "
            f"round-off-close to the model")


# ---------------------------------------------------------------------------
# obligation (c): control rows vs the s33 gather level and the C1 0b numbers
# (printed beside each other; a render ratio more than 0.25 above the gather
# ratio is REPORTED to the user, not gated). The same gather-level numbers
# feed the per-region max() FRONT limit of rule (2) via
# _gather_level_ratios().
# ---------------------------------------------------------------------------

def _c1_0b_numbers(lens):
    """The recorded C1 step-0b max p99.9 ratios per region: parse the log
    when present, else the recorded fallback (both from the C1 run)."""
    if _C1_0B_LOG.exists():
        worst = {"full": 0.0, "edge": 0.0}
        pat = re.compile(r"\[q12d\] tiled lens " + re.escape(lens)
                         + r" .*full:.*ratio=\([^,]*,([0-9.eE+-]+)\);"
                         + r" edge:.*ratio=\([^,]*,([0-9.eE+-]+)\)")
        for line in _C1_0B_LOG.read_text().splitlines():
            m = pat.search(line)
            if m:
                worst["full"] = max(worst["full"], float(m.group(1)))
                worst["edge"] = max(worst["edge"], float(m.group(2)))
        if worst["full"] > 0.0 or worst["edge"] > 0.0:
            return worst, str(_C1_0B_LOG)
    return dict(_C1_0B_RECORDED[lens]), "recorded C1 step-0b (c1-q12d.log)"


@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
def test_sensitivity_control_vs_gather_level(lens):
    """Obligation (c): one control layout per lens — the render-level
    control p99.9 ratio is printed beside the s33 GATHER-level ratio
    (``tests/fixtures/truth.stress_ratio``, read-only) and beside the C1
    step-0b number. A render ratio more than 0.25 above the gather ratio is
    REPORTED to the user, not gated (the gated control rule is G-C9; the
    render-level control number is the one the rule-(2) max() inherits)."""
    name = "l1g8_hdr16"
    sc_c = _scene(lens, name, "small", control=True)
    ref_c, _lc, _sc = _reference(sc_c)
    eng_c, _lc2, _sc2 = _engine_render("tiled", sc_c)
    res = front_stress_ratio(_truth(sc_c), ref_c, eng_c)
    render_ratios = {reg: res[reg]["ratio"][1] for reg in ("full", "edge")}
    gather_ratios = _gather_level_ratios(lens)
    c1, c1_src = _c1_0b_numbers(lens)
    print(f"[c5-sensitivity-c] {name} lens {lens} control rows:\n"
          f"  render-level (G-C9 family) : full={render_ratios['full']:.3g} "
          f"edge={render_ratios['edge']:.3g}\n"
          f"  gather-level (s33 rule)    : full={gather_ratios['full']:.3g} "
          f"edge={gather_ratios['edge']:.3g}\n"
          f"  C1 step-0b ({c1_src})      : full={c1['full']:.3g} "
          f"edge={c1['edge']:.3g}")
    for reg in ("full", "edge"):
        over = render_ratios[reg] - gather_ratios[reg]
        if over > 0.25:
            print(f"[c5-sensitivity-c] REPORT (not gated): {name} lens "
                  f"{lens} {reg} render-level control ratio "
                  f"{render_ratios[reg]:.3g} is {over:.3g} above the "
                  f"gather-level value {gather_ratios[reg]:.3g} (> 0.25)")


# ---------------------------------------------------------------------------
# small-scale K assertions run at collection-cheap cost in the fast pass
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("lens", ["35", "50"])
def test_precond_small_scale_geometry(lens):
    """The C5 method: the 384x512 frame with corpus_ref_long_edge set gives
    pix_scale 0.35854 — front K 91 (lens 35) / 87 (lens 50), back K 67,
    both N = 324 — asserted from the real tensor boxes (no render)."""
    sc = _scene(lens, "l1g8_hdr16", "small", control=False)
    _assert_small_scale(lens, sc)
