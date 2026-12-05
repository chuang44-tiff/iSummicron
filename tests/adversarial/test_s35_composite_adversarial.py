"""s35 Tier B adversarial (composite lens): break the front-over composite.

locked-spec-s35-composite.md §2 (V2 + V2b + V2c, OB-1 ii, OB-10 ramp,
OB-11 clamp) in the reference engine, behind ``front_focus``. Every test is
a small synthetic render on a HAND-BUILT schema-2.0 tensor dict (pix_scale
1, back box 15, front box 31); nothing under runs/, no other checkout, no
real tensor. Invariants are chosen so they need no oracle written by the
coder (``tests/fixtures/front_truth.py`` is not used here):

- convexity: with the bright pass off and flat colours, every output pixel
  is a convex mix of the inputs (no dark rim, no halo, no overshoot);
- flat-field invariance, including a front plane covering the whole frame;
- energy (frame totals) on HDR lights with the energy-honest L1 stamp;
- the front blur crosses the silhouette onto the sharp subject, and a
  back-over-front (wrong order) composite is rejected by the same check;
- empty front rows vanish exactly (NaN kernels in unused rows change no
  byte; same process, same reference engine);
- dp -> 0+ converges to the front-free render over an in-focus subject;
- cancel raises inside the V2b gathers and inside the front scatter, OFF
  and ON, and no front line is emitted after a cancel;
- the memory estimator's front phase bounds the tracemalloc peak.

No test asserts bit-identity across FFT batch or chunk sizes or between
engines; byte comparisons are reference-engine renders of the same shape in
the same process. Known quirks (hard 45 deg wedges with output-side field
weights, the centre-column seam) are avoided by geometry, not "fixed".
"""
from __future__ import annotations

import contextlib
import importlib
import io
import threading
import tracemalloc
import warnings

import numpy as np
import pytest

FOCUS = 0.7
R = 12
D = 11
BOX_B = 15
BOX_F = 31
PF, PB = BOX_F // 2, BOX_B // 2
N = 96
FRONT_DP = (0.1, 0.3, 0.6, 1.0)
OD = np.linspace(FOCUS, 20.0, D)


def _cv():
    """The LIVE convolve module (other tests re-import it; _front reaches the
    live one lazily, so a stale module object would make spies no-ops)."""
    return importlib.import_module("summicron.render.convolve")


def _fm():
    return importlib.import_module("summicron.render._front")


def _api():
    return importlib.import_module("summicron.render.api")


# ---------------------------------------------------------------------------
# hand-built schema-2.0 tensor (asymmetric kernels; front != back by design)
# ---------------------------------------------------------------------------

def _gauss(size, cy, cx, sy, sx):
    ys = np.arange(size, dtype=np.float64) - cy
    xs = np.arange(size, dtype=np.float64) - cx
    yy, xx = np.meshgrid(ys, xs, indexing="ij")
    return np.exp(-(yy * yy / (2.0 * sy * sy) + xx * xx / (2.0 * sx * sx)))


def _back_kernels():
    k = np.zeros((R, D, BOX_B, BOX_B), dtype=np.float32)
    c = BOX_B // 2
    k[:, 0, c, c] = 1.0
    for r in range(R):
        for d in range(1, D):
            g = _gauss(BOX_B, c + 1 + (d % 3) + (r % 2), c - 1 - (d % 2),
                       1.4 + 0.06 * r + 0.02 * d, 1.9 + 0.05 * r + 0.03 * d)
            k[r, d] = g / g.sum()
    return k


def _front_kernels(dps, box=BOX_F):
    kf = np.zeros((R, len(dps), box, box), dtype=np.float64)
    c = box // 2
    for r in range(R):
        for j in range(len(dps)):
            s = 2.0 + 1.6 * j / max(len(dps) - 1, 1)
            g = _gauss(box, c + 3 + (j % 3) + (r % 2), c - 4 - (r % 3),
                       s + 0.05 * r, 1.3 * s)
            g = g + 0.4 * _gauss(box, c - 4 - (j % 2), c + 5 + (r % 4),
                                 1.2 * s, s)
            g = g + 0.02 * _gauss(box, c, c, 7.0, 7.0)
            kf[r, j] = g / g.sum()
    return kf.astype(np.float32)


def _front_kernels_isotropic(dps, box=BOX_F):
    """Radially symmetric, bin-independent front kernels: rotation and the
    output-side field weights (hard 45 deg wedges, a reproduced quirk) then
    cannot move energy, so a frame-energy invariant isolates the composite."""
    kf = np.zeros((R, len(dps), box, box), dtype=np.float64)
    c = box // 2
    for j in range(len(dps)):
        s = 2.0 + 1.6 * j / max(len(dps) - 1, 1)
        g = _gauss(box, c, c, s, s) + 0.02 * _gauss(box, c, c, 6.0, 6.0)
        kf[:, j] = g / g.sum()
    return kf.astype(np.float32)


def make_tensor(dps=FRONT_DP, box=BOX_F, isotropic=False):
    od_front = np.array([1.0 / (1.0 / FOCUS + dp) for dp in dps])
    kf = (_front_kernels_isotropic(dps, box) if isotropic
          else _front_kernels(dps, box))
    return {
        "kernels": _back_kernels(),
        "radial_edges": np.linspace(0.0, 1.0, R + 1),
        "defocus_ratios": np.linspace(0.0, 1.0, D),
        "object_distances_m": OD.copy(),
        "corpus_ref_long_edge": np.int64(N),      # pix_scale = 1 at N
        "focus_distance_m": np.array(FOCUS),
        "schema_version": "2.0",
        "front": {
            "kernels": kf,
            "signed_diopters": np.array(dps, dtype=np.float64),
            "object_distances_m": od_front,
            "labels": np.array(dps, dtype=np.float64),
            "box": box,
        },
    }


def z_front(dp):
    return np.float32(1.0 / (1.0 / FOCUS + dp))


def front_mask_of(depth):
    """Front = nearer than the float32 focus node (the depth maps here are
    float32 and the focus pixels hold exactly ``np.float32(FOCUS)``; a float64
    sign test against 1/0.7 would call every focus pixel front)."""
    return np.asarray(depth, dtype=np.float32) < np.float32(FOCUS)


def render(tensor, img_lin, depth, *, mask="auto", front_focus=True,
           occlusion="off", stats=None, lines=None, cancel=None,
           bright_thresh=1e9, bright_stamp_gain=None):
    """Linear in, linear out (hdr_source='macos' keeps img_lin as given)."""
    if isinstance(mask, str):
        mask = front_mask_of(depth)
    sink = lines.append if lines is not None else None
    with contextlib.redirect_stdout(io.StringIO()), \
            warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _, lin = _cv().render(
            np.ascontiguousarray(img_lin, dtype=np.float32), tensor,
            depth_m=depth.astype(np.float32), hdr_source="macos",
            occlusion_compositing=occlusion, front_focus=front_focus,
            front_mask=mask, stats=stats, on_progress=sink, cancel=cancel,
            bright_thresh=bright_thresh, bright_stamp_gain=bright_stamp_gain,
        )
    return lin


# ---------------------------------------------------------------------------
# 1. flat field: a front plane covering the WHOLE frame (S = frame, S_b and
#    the V2b / V2c behind sources empty)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("occlusion", ["off", "on"])
@pytest.mark.slow
def test_whole_frame_front_plane_flat_field_and_line(occlusion):
    """Every pixel front, depths through every node AND beyond the last one
    (Q3 clamp): u = 1 - m is zero everywhere, so V2b and V2c have no source
    at all. A flat image must stay flat (G-B1 ceiling 2e-6) and the line
    reports 100 % front."""
    tensor = make_tensor()
    c = np.float32(0.3)
    img = np.full((N, N, 3), c, dtype=np.float32)
    dps = np.linspace(0.003, 1.4, N)                  # 1.4 > last node 1.0
    depth = np.broadcast_to(
        np.array([z_front(x) for x in dps], np.float32)[None, :], (N, N)
    ).copy()
    st, lines = {}, []
    out = render(tensor, img, depth, occlusion=occlusion, stats=st,
                 lines=lines)
    assert np.isfinite(out).all()
    dev = float(np.abs(out - c).max() / c)
    assert dev <= 2e-6, dev
    fc = [ln for ln in lines if ln.startswith("  front-composite:")]
    assert len(fc) == 1 and "front_px=100.000%" in fc[0], fc
    assert st["front_support_px"] == N * N
    assert abs(st["front_energy_ratio"] - 1.0) <= 2e-6


@pytest.mark.parametrize("occlusion", ["off", "on"])
@pytest.mark.slow
def test_whole_frame_front_textured_energy_and_range(occlusion):
    """Whole-frame textured front (ramp through all nodes): the output stays
    inside the input's per-channel range (scatter + normalisation is a convex
    mix), and the frame energy stays within 0.5 % of the input (G-B2 scale)."""
    tensor = make_tensor()
    rng = np.random.default_rng(7)
    img = rng.uniform(0.1, 0.4, size=(N, N, 3)).astype(np.float32)
    dps = np.linspace(0.01, 1.3, N)
    depth = np.broadcast_to(
        np.array([z_front(x) for x in dps], np.float32)[None, :], (N, N)
    ).copy()
    out = render(tensor, img, depth, occlusion=occlusion)
    tol = 1e-6
    for ch in range(3):
        assert out[..., ch].min() >= img[..., ch].min() - tol
        assert out[..., ch].max() <= img[..., ch].max() + tol
    ratio = float(out.sum()) / float(img.sum())
    assert abs(ratio - 1.0) <= 5e-3, ratio


# ---------------------------------------------------------------------------
# 2. halos / dark rims at the silhouette; front and back at the same pixel
# ---------------------------------------------------------------------------

RED = np.array([0.6, 0.0, 0.0], dtype=np.float32)
GREEN = np.array([0.0, 0.5, 0.0], dtype=np.float32)
SIL = 30   # silhouette column: front = x < SIL (far from the centre seam)


def red_over_green(back_z):
    """A flat red front plane (x < SIL, +0.6 D) over a flat green subject /
    background at ``back_z`` (FOCUS = sharp subject; larger = defocused)."""
    img = np.empty((N, N, 3), dtype=np.float32)
    img[:] = GREEN
    img[:, :SIL] = RED
    depth = np.full((N, N), np.float32(back_z), dtype=np.float32)
    depth[:, :SIL] = z_front(0.6)
    return img, depth


@pytest.mark.parametrize("back_z", [FOCUS, 5.0, 20.0])
@pytest.mark.slow
def test_no_dark_rim_no_halo_partition_of_two_colours_off(back_z):
    """OFF: red over green, bright pass off. Every pixel must be a convex mix
    of the two inputs: r/0.6 + g/0.5 == 1 (a dark rim makes it < 1, a halo
    or double count > 1) and b == 0. Covers the subject-side band (front
    spill + sharp subject), the defocused-background band (front spill +
    back blur at the SAME pixel, V2b on S_b) and the front interior (V2c)."""
    tensor = make_tensor()
    img, depth = red_over_green(back_z)
    out = render(tensor, img, depth)
    s = out[..., 0] / 0.6 + out[..., 1] / 0.5
    assert float(np.abs(s - 1.0).max()) <= 1e-5, float(np.abs(s - 1.0).max())
    assert float(np.abs(out[..., 2]).max()) <= 1e-6
    assert float(out.min()) >= -1e-6


def test_no_dark_rim_partition_under_on_sharp_subject():
    """ON with a sharp subject: B is the subject itself (no regime-b depth
    edge), so the same partition-of-two-colours must hold exactly. (With a
    defocused background, ON leaks front colour into the back blur: that is
    OB-4, open, and is deliberately not asserted here.)"""
    tensor = make_tensor()
    img, depth = red_over_green(FOCUS)
    out = render(tensor, img, depth, occlusion="on")
    s = out[..., 0] / 0.6 + out[..., 1] / 0.5
    assert float(np.abs(s - 1.0).max()) <= 1e-5


# ---------------------------------------------------------------------------
# 3. the subject must not cut off the foreground blur; wrong layer order
# ---------------------------------------------------------------------------

ROW = 20          # one wedge band, away from the centre row/column seams


def spill_profile(out):
    """Red fraction on the SUBJECT side, x = SIL .. SIL+5, on ROW."""
    return out[ROW, SIL:SIL + 6, 0] / 0.6


def assert_front_spills_over_subject(out):
    prof = spill_profile(out)
    # the out-of-focus foreground spreads semi-transparently over the sharp
    # subject: a visible red fraction right at the silhouette, decaying
    # (never growing) away from it, still present 5 px in.
    assert prof[0] >= 0.10, prof
    assert prof[5] > 1e-3, prof
    assert np.all(np.diff(prof) <= 1e-6), prof


def test_front_blur_crosses_onto_the_sharp_subject():
    tensor = make_tensor()
    img, depth = red_over_green(FOCUS)
    out = render(tensor, img, depth)
    assert_front_spills_over_subject(out)
    # The folded path (switch off) keeps the sharp subject pure green: the
    # liveness of the check above is the front composite itself.
    fold = render(tensor, img, depth, front_focus=False, mask=None)
    assert float(fold[ROW, SIL:SIL + 6, 0].max()) <= 1e-6


def test_back_over_front_mutant_is_rejected(monkeypatch):
    """A wrong-order composite (the sharp subject OVER the front layer:
    subject pixels keep B', front pixels keep C_F/A_F) must fail the spill
    check that the product passes."""
    fm = _fm()
    real = fm.front_composite

    def back_over_front(**kw):
        res = real(**kw)
        m = np.asarray(kw["front_mask"], dtype=bool)[:, :, None]
        front_only = res["C_F"] / np.maximum(res["A_F"], 1e-3)[:, :, None]
        res = dict(res)
        res["out"] = np.where(m, front_only, res["B_prime"]).astype(np.float32)
        return res

    monkeypatch.setattr(fm, "front_composite", back_over_front)
    tensor = make_tensor()
    img, depth = red_over_green(FOCUS)
    out = render(tensor, img, depth)
    with pytest.raises(AssertionError):
        assert_front_spills_over_subject(out)


# ---------------------------------------------------------------------------
# 4. energy: HDR front lights with the energy-honest L1 stamp (gain 1)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("size", [1, 3, 9])
@pytest.mark.parametrize("level", [5.0, 100.0])
@pytest.mark.slow
def test_hdr_front_light_never_loses_frame_energy_l1_gain1(size, level):
    """A single HDR front light (+1.0 D, fully defocused: a_f ~ 0) over a
    dark sharp subject, bright pass ON (thresh 1.0) with the L1 stamp at
    gain 1.0 (energy-neutral). Isotropic front kernels keep the wedge quirk
    out of the sum. The light may not LOSE energy (no dark hole, no swallowed
    spill): ratio >= 0.999, finite, non-negative, and the stats key equals the
    measured ratio. The GAIN above 1 (V2/V2c normalisation at front pixels,
    den = A_F + t*bc < 1) is the known B4E / OB-6 / OB-7 behaviour and is
    printed, never gated here (measured +0.2 % at 1 px up to +14.6 % for a
    9x9 light at 100x)."""
    tensor = make_tensor(isotropic=True)
    img = np.full((N, N, 3), 0.02, dtype=np.float32)
    y, x, h = 30, 66, size // 2
    img[y - h:y - h + size, x - h:x - h + size] = level
    depth = np.full((N, N), FOCUS, dtype=np.float32)
    depth[y - h:y - h + size, x - h:x - h + size] = z_front(1.0)
    st = {}
    out = render(tensor, img, depth, stats=st, bright_thresh=1.0,
                 bright_stamp_gain=1.0)
    assert np.isfinite(out).all() and float(out.min()) >= -1e-6 * level
    ratio = float(out.sum()) / float(img.sum())
    print(f"REPORT size={size} level={level}: frame energy ratio "
          f"{ratio:.4f}, den_min {st['front_den_min']:.4f}")
    # The only admissible loss is the reproduced Q13(iv) empty-skip quirk: a
    # row whose max omega is below _EMPTY_SKIP_THRESH (0.01) is dropped, e.g.
    # the snap row 0 with omega_0 = a_f ~ 0.006 for a lone light at 1.0 D, so
    # at most 1 % of the light's own excess energy may vanish.
    excess = float((img - 0.02).sum())
    floor = float(img.sum()) - _cv()._EMPTY_SKIP_THRESH * excess
    assert float(out.sum()) >= floor * (1.0 - 1e-6), (
        ratio, float(out.sum()), floor, st["front_den_min"])
    assert abs(st["front_energy_ratio"] - ratio) <= 1e-6


@pytest.mark.parametrize("occlusion", ["off", "on"])
@pytest.mark.slow
def test_output_is_affine_in_the_l1_stamp_gain(occlusion):
    """The L1 stamp gain multiplies the bright split only, in the back pass,
    V2b, the front colour scatter and the V2c inpaint colour, while every
    coverage / denominator is gain-free (L1, never the stamp). So the render
    must be affine in the gain: out(3) - out(2) == out(2) - out(1) up to
    float32 round-off, with HDR front lights, a back light and an in-focus
    light, OFF and ON. A coverage built with the stamp, or a gain applied
    twice, breaks it. The stamp must also reach the front spill (liveness)."""
    tensor = make_tensor()
    rng = np.random.default_rng(4)
    img = rng.uniform(0.02, 0.3, size=(N, N, 3)).astype(np.float32)
    img[28:31, 64:67] = 8.0
    img[60:63, 28:31] = 40.0
    img[40:45, 50:55] = 3.0
    depth = np.full((N, N), 5.0, dtype=np.float32)
    depth[20:50, 55:80] = z_front(0.6)
    depth[55:70, 20:40] = z_front(1.0)
    depth[38:48, 48:58] = np.float32(FOCUS)
    outs = [render(tensor, img, depth, occlusion=occlusion, bright_thresh=1.0,
                   bright_stamp_gain=g).astype(np.float64)
            for g in (1.0, 2.0, 3.0)]
    d1, d2 = outs[1] - outs[0], outs[2] - outs[1]
    scale = max(1.0, float(np.abs(outs[2]).max()))
    assert float(np.abs(d2 - d1).max()) <= 2e-6 * scale, (
        float(np.abs(d2 - d1).max()), scale)
    # liveness: the 40x front light inside the +1.0 D block spills its
    # stamped part onto the background just outside the block (row 62,
    # 3..6 px right of the block edge x = 39).
    assert float(np.abs(d1[62, 42:46]).max()) > 1e-3


# ---------------------------------------------------------------------------
# 5. empty front rows vanish exactly
# ---------------------------------------------------------------------------

def _front_rows_called(monkeypatch, tensor, img, depth):
    """Run once with a spy and return the set of front d_idx scattered."""
    cv = _cv()
    real = cv._scatter_one_slab_fixed_d_basis
    rows = set()

    def spy(*a, **kw):
        if kw.get("kH") == BOX_F:
            rows.add(int(kw["d_idx"]))
        return real(*a, **kw)

    monkeypatch.setattr(cv, "_scatter_one_slab_fixed_d_basis", spy)
    out = render(tensor, img, depth)
    monkeypatch.setattr(cv, "_scatter_one_slab_fixed_d_basis", real)
    return rows, out


def test_unused_front_rows_change_no_byte_even_as_nan(monkeypatch):
    """Front pixels only near the first node: every front row the scatter
    never runs (empty or below the Q13(iv) skip) can hold NaN kernels and the
    output must not change by one byte (an empty slab must vanish by branch,
    never by arithmetic: 0 * NaN would poison it)."""
    tensor = make_tensor()
    rng = np.random.default_rng(3)
    img = rng.uniform(0.05, 0.6, size=(N, N, 3)).astype(np.float32)
    depth = np.full((N, N), 5.0, dtype=np.float32)
    depth[30:62, 20:44] = z_front(0.12)
    rows, ref = _front_rows_called(monkeypatch, tensor, img, depth)
    unused = [j for j in range(1, len(FRONT_DP) + 1) if j not in rows]
    assert unused, rows
    poisoned = make_tensor()
    for j in unused:
        poisoned["front"]["kernels"][:, j - 1] = np.nan
    lines = []
    out = render(poisoned, img, depth, lines=lines)
    assert out.tobytes() == ref.tobytes()
    fp = [ln for ln in lines if ln.startswith("  front-pass:")]
    assert fp == [f"  front-pass: active_front_slabs="
                  f"{len(rows - {0})}/{len(FRONT_DP)}, K={BOX_F}"], fp


# ---------------------------------------------------------------------------
# 6. continuity at the focus plane over an in-focus subject
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("occlusion", ["off", "on"])
def test_front_at_zero_plus_converges_to_front_free(occlusion):
    """Front pixels at +1e-5 D over an in-focus textured subject: the snap
    alpha is 1, every front source sits on the delta row, so the composite
    must reproduce the front-free render (same shapes, same process)."""
    tensor = make_tensor()
    rng = np.random.default_rng(5)
    img = rng.uniform(0.05, 0.8, size=(N, N, 3)).astype(np.float32)
    depth = np.full((N, N), FOCUS, dtype=np.float32)
    depth[20:60, 15:45] = np.float32(1.0 / (1.0 / FOCUS + 1e-5))
    mask = front_mask_of(depth)
    assert mask.sum() == 40 * 30
    out = render(tensor, img, depth, mask=mask, occlusion=occlusion)
    ref = render(tensor, img, np.full((N, N), FOCUS, np.float32),
                 mask=None, front_focus=False, occlusion=occlusion)
    np.testing.assert_allclose(out, ref, rtol=1e-6, atol=1e-7)


# ---------------------------------------------------------------------------
# 7. a small far-front object over a near-focus surface (front vs back side)
# ---------------------------------------------------------------------------

def _light_on_surface(surface_dp):
    img = np.full((N, N, 3), 0.2, dtype=np.float32)
    img[60:63, 30:33] = 0.95
    depth = np.full((N, N), FOCUS, dtype=np.float32)
    depth[45:85, 12:55] = np.float32(1.0 / (1.0 / FOCUS + surface_dp))
    depth[60:63, 30:33] = z_front(1.0)
    return img, depth


def test_far_front_light_continuous_across_focus_of_its_surface():
    # (strict xfail REMOVED — OB-15, RULINGS 2026-11-20 STOP-3 ruling: the
    # V2c behind mask is the continuous u = 1 - m*(1 - a_f); the product now
    # blurs a front light continuously across the focus of its own surface,
    # so this test must pass.)
    tensor = make_tensor()
    res = {}
    for sdp in (-0.002, +0.002):
        img, depth = _light_on_surface(sdp)
        out = render(tensor, img, depth)
        win = (slice(45, 78), slice(15, 48))
        e = float((out[win] - 0.2).sum()) / float((img[win] - 0.2).sum())
        res[sdp] = (float(out[61, 31, 0]), e)
    (pb, eb), (pf, ef) = res[-0.002], res[+0.002]
    assert abs(pf - pb) <= 0.05 * pb, res
    assert abs(ef - eb) <= 0.05 * eb, res


# ---------------------------------------------------------------------------
# 8. cancel inside V2b and inside the front scatter
# ---------------------------------------------------------------------------

def _cancel_scene():
    tensor = make_tensor()
    rng = np.random.default_rng(9)
    img = rng.uniform(0.05, 0.6, size=(N, N, 3)).astype(np.float32)
    depth = np.full((N, N), 5.0, dtype=np.float32)
    depth[30:62, 20:44] = z_front(0.6)
    return tensor, img, depth


@pytest.mark.parametrize("occlusion", ["off", "on"])
def test_cancel_after_alpha_blend_line_raises(occlusion):
    """The event is set when the back pass reports ``α-blend:``; the front
    work (V2b gathers under OFF, front scatter under ON) must honour it:
    CancelledError, and no front line is emitted."""
    tensor, img, depth = _cancel_scene()
    ev = threading.Event()
    lines = []

    def sink(line):
        lines.append(line)
        if "α-blend" in line:
            ev.set()

    with pytest.raises(_api().CancelledError):
        with contextlib.redirect_stdout(io.StringIO()):
            _cv().render(img, tensor, depth_m=depth, hdr_source="macos",
                         occlusion_compositing=occlusion, front_focus=True,
                         front_mask=front_mask_of(depth), on_progress=sink,
                         cancel=ev)
    assert any("α-blend" in ln for ln in lines), lines
    assert not any(ln.startswith("  front-") for ln in lines), lines


@pytest.mark.parametrize("occlusion", ["off", "on"])
@pytest.mark.parametrize("kth", [1, 3])
def test_cancel_inside_front_scatter_raises(monkeypatch, occlusion, kth):
    tensor, img, depth = _cancel_scene()
    cv = _cv()
    real = cv._scatter_one_slab_fixed_d_basis
    ev = threading.Event()
    seen = [0]

    def spy(*a, **kw):
        if kw.get("kH") == BOX_F:
            seen[0] += 1
            if seen[0] == kth:
                ev.set()
        return real(*a, **kw)

    monkeypatch.setattr(cv, "_scatter_one_slab_fixed_d_basis", spy)
    lines = []
    with pytest.raises(_api().CancelledError):
        render(tensor, img, depth, occlusion=occlusion, lines=lines,
               cancel=ev)
    assert seen[0] == kth, "nothing may run after the cancelled call"
    assert not any(ln.startswith("  front-") for ln in lines), lines


# ---------------------------------------------------------------------------
# 9. memory estimator vs the measured peak with more front slabs
# ---------------------------------------------------------------------------

def _mem_check(n_front, h, w, slack=512 * 1024):
    dps = tuple(np.linspace(0.1, 2.0, n_front))
    tensor = make_tensor(dps)
    rng = np.random.default_rng(3)
    img = rng.uniform(0.05, 0.9, size=(h, w, 3)).astype(np.float32)
    ramp = np.linspace(0.01, dps[-1] * 1.05, w)
    depth = np.broadcast_to(
        np.array([z_front(x) for x in ramp], np.float32)[None, :], (h, w)
    ).copy()
    depth[: h // 4] = 20.0
    mask = front_mask_of(depth)
    lines = []
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        b0 = tracemalloc.get_traced_memory()[0]
        render(tensor, img, depth, mask=mask, lines=lines)
        delta = tracemalloc.get_traced_memory()[1] - b0
    finally:
        tracemalloc.stop()
    assert f"  front-pass: active_front_slabs={n_front}/{n_front}, K={BOX_F}" \
        in lines, [ln for ln in lines if "front" in ln]
    est = _cv()._estimate_peak_breakdown(
        h, w, D, kernel_size=BOX_B, n_radial=R,
        front_slabs=n_front + 1, front_kernel_size=BOX_F,
    )
    phase = max(est["prep"], est["gather"], est["over"], est["front"])
    assert phase >= 0.98 * delta - slack, (
        f"UNDER-estimate F={n_front} {h}x{w}: phase {phase} < 0.98 x "
        f"measured {delta} - {slack}")


@pytest.mark.slow
def test_memory_estimate_bounds_front_phase_shipped_f12():
    """F = 12 (the ruled FH2 list), every front row active."""
    _mem_check(12, 192, 144)


@pytest.mark.slow
def test_memory_estimate_bounds_front_phase_many_nodes():
    # (strict xfail REMOVED — FIX-4, RULINGS 2026-11-20: the estimator now
    # counts the front-phase resident set as rendered — omega (F+1)*P and
    # w_f (F+1)*P plus the front_slab_weights temporaries; the 0.98 contract
    # must hold at F = 48 unchanged.)
    _mem_check(48, 192, 144)
