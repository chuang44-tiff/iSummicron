"""s35 Tier A adversarial, signed lens: the signed lookup and schema v2.

Wrong-polarity probes for the front-of-focus lookup (locked-spec-s35.md §1
E1-E5, §2, §3 A4/A5; RULINGS 2026-11-17 Q2c, Q3, Q5). Every discriminating
check is a helper that is run on the real code AND on a planted mutant
(flipped sign, folded |ddp|, reversed front node order, front kernels
replaced by back kernels); the mutant must make the helper raise, which
proves the check can fail.

Self-contained: every tensor is a small synthetic v2 file built in
``tmp_path`` (R = 2 radial bins, back box 31, front box 183, F = 12 FH2
nodes); the only shipped files used are the wheel v1 artifacts reached via
``RenderOptions.lens``. Nothing under ``runs/`` is read.

The pipeline renders use the FIXED SYNTHETIC ENTRY: ``render_image`` ->
``convolve._run_render_pipeline`` with ONLY
``summicron.depth.estimate.extract_lidar_depth`` monkeypatched.

Front kernels of the synthetic tensor are thin RINGS of distinct radius per
node (rotation invariant, so ``rot_deg`` and the 8 wedges do not blur the
identification); back kernels are small asymmetric Gaussians. With
``corpus_ref_long_edge`` equal to the image long edge, ``pix_scale = 1`` and
the kernels are used unzoomed, so the radius of the light's spread names the
front node that rendered it.
"""
from __future__ import annotations

import contextlib
import functools
import io
import warnings
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from summicron.depth import diopter as dio
from summicron.depth import estimate as est
from summicron.psf_model import ray_kernel as rk
from summicron.render import convolve
from summicron.render.api import RenderOptions, render_image
from summicron.render.convolve import TensorValidationError, load_tensor
from tests.fixtures.synthetic_tensor_v2 import (
    D_DEFAULT,
    U2_NOTE,
    fixture_pitch_um,
    fixture_scale_keys,
    make_synthetic_v1_dict,
)

FOCUS = 0.7
Z_FAR = 20.0
ANCHOR = 2.0
FH2 = (0.1, 0.2, 0.3, 0.4, 0.6, 0.8, 1.0, 1.2, 1.4, 1.6, 1.8, 2.0)
F = len(FH2)
R_S = 2          # radial bins of the small synthetic tensor
HB = 31          # back box (odd; the loader never pins the back box)
HF = 183         # front box (MIN_FRONT_BOX_V2)
NPIX = 128       # image side; corpus_ref_long_edge = NPIX -> pix_scale 1
RHO = 5.0 + 3.0 * np.arange(F)    # ring radius per front node, px
LIGHT = (64, 64)
TAP = (0.1, 0.1)                   # -> pixel (12, 12), far from the rings
TAP_PX = (12, 12)
BG_U8 = 20


# ---------------------------------------------------------------------------
# synthetic tensors
# ---------------------------------------------------------------------------

def _ring(H: int, rho: float, sig: float = 0.5) -> np.ndarray:
    c = H // 2
    yy, xx = np.mgrid[0:H, 0:H] - c
    g = np.exp(-((np.hypot(yy, xx) - rho) ** 2) / (2.0 * sig * sig))
    return g / g.sum()


def _v1_base() -> dict:
    d = make_synthetic_v1_dict(R=R_S, H=HB)
    d["corpus_ref_long_edge"] = np.int64(NPIX)
    d.update(fixture_scale_keys(R_S, D_DEFAULT, NPIX))
    return d


@functools.lru_cache(maxsize=1)
def _v2_items() -> tuple:
    kf = np.stack(
        [np.stack([_ring(HF, RHO[k]) for k in range(F)]) for _ in range(R_S)]
    ).astype(np.float32)
    d = rk.assemble_front_block(
        _v1_base(), kf, np.asarray(FH2, dtype=np.float64),
        front_transmission=np.full((R_S, F), 0.98),
        front_transmission_nominal_disc=np.ones((R_S, F)),
        front_pixel_pitch_um=np.full((R_S, F), fixture_pitch_um(NPIX)),
        front_build=np.array("optiland 0.6.3 seed=24 rays_grid=1600 git=adv35"),
    )
    return tuple(d.items())


def _v2() -> dict:
    return {k: np.array(v, copy=True) for k, v in _v2_items()}


def _resha(d: dict) -> dict:
    """Recompute both stored sha256 keys so a planted kernel defect is
    caught by its own rule, never masked by a sha mismatch."""
    d["kernels_sha256"] = np.array(rk.array_sha256(np.asarray(d["kernels"])))
    d["kernels_front_sha256"] = np.array(
        rk.array_sha256(np.asarray(d["kernels_front"])))
    return d


def _write(tmp_path: Path, d: dict, name: str = "t.npz") -> Path:
    p = tmp_path / name
    np.savez(str(p), **d)
    return p


def _reject(tmp_path: Path, d: dict, match: str):
    p = _write(tmp_path, d)
    with pytest.raises(TensorValidationError, match=match):
        load_tensor(p)


# ---------------------------------------------------------------------------
# 1. signed_equivalent_depth (diopter): side, magnitude, polarity
# ---------------------------------------------------------------------------

def _signed(depth, *, gain=1.0, anchor=ANCHOR, nodes=FH2):
    # looked up at call time so a monkeypatched mutant is what runs
    return dio.signed_equivalent_depth(
        depth, anchor, gain=gain, z_focus=FOCUS, z_far=Z_FAR,
        front_nodes_dp=np.asarray(nodes, dtype=np.float64),
    )


def _check_diopter_polarity(gain: float = 1.0) -> None:
    near, far = 1.0, 5.0
    hair_n = np.nextafter(ANCHOR, 0.0)
    hair_f = np.nextafter(ANCHOR, np.inf)
    depth = np.array([[near, far, ANCHOR, hair_n, hair_f]], dtype=np.float64)
    z_t, front, beyond, _st = _signed(depth, gain=gain)
    assert front.tolist() == [[True, False, False, True, False]], front
    assert not beyond.any()
    assert z_t[0, 0] < np.float32(FOCUS)          # front side: nearer object
    assert z_t[0, 1] > np.float32(FOCUS)          # back side: farther object
    assert z_t[0, 2] == np.float32(FOCUS)         # at the anchor: the focus
    # the signed offset is carried exactly (front is positive, E1)
    dp_near = 1.0 / near - 1.0 / ANCHOR
    got = 1.0 / float(z_t[0, 0]) - 1.0 / FOCUS
    assert np.isclose(got, gain * dp_near, rtol=1e-5, atol=0.0), (got, dp_near)
    # back, focus and hair-behind pixels are today's folded values
    ref = dio.diopter_equivalent_depth(
        depth, ANCHOR, gain=gain, z_focus=FOCUS, z_far=Z_FAR)
    keep = ~front
    assert z_t[keep].tobytes() == ref[keep].tobytes()


@pytest.mark.parametrize("gain", [1.0, 2.0, 0.5])
def test_diopter_side_and_magnitude(gain):
    _check_diopter_polarity(gain)


def test_diopter_polarity_check_catches_flipped_sign(monkeypatch):
    real = dio.signed_equivalent_depth

    def flipped(depth_m, anchor_m, **kw):
        z, fr, be, st = real(depth_m, anchor_m, **kw)
        d = np.asarray(depth_m, dtype=np.float64)
        return z, np.isfinite(d) & ~fr & (d != anchor_m), be, st

    monkeypatch.setattr(dio, "signed_equivalent_depth", flipped)
    with pytest.raises(AssertionError):
        _check_diopter_polarity()


def test_diopter_polarity_check_catches_folding(monkeypatch):
    def folded(depth_m, anchor_m, *, gain, z_focus, z_far, front_nodes_dp, eps_m=1e-3):
        z = dio.diopter_equivalent_depth(
            depth_m, anchor_m, gain=gain, z_focus=z_focus, z_far=z_far, eps_m=eps_m)
        d = np.asarray(depth_m, dtype=np.float64)
        fr = np.isfinite(d) & (1.0 / np.maximum(d, eps_m) - 1.0 / anchor_m > 0)
        return z, fr, np.zeros_like(fr), {}

    monkeypatch.setattr(dio, "signed_equivalent_depth", folded)
    with pytest.raises(AssertionError):
        _check_diopter_polarity()


def _check_monotone_across_focus(depth: np.ndarray, gain: float = 1.0) -> None:
    """z_t must be monotone in depth THROUGH the focus plane: a folded or
    mirrored lookup turns back at the anchor."""
    z_t, front, _b, _s = _signed(depth[None, :], gain=gain)
    z = z_t[0].astype(np.float64)
    order = np.argsort(depth, kind="stable")
    assert np.all(np.diff(z[order]) >= 0.0), "z_t not monotone across focus"
    assert np.all(z[front[0]] <= np.float32(FOCUS))
    assert np.all(z[~front[0]] >= np.float32(FOCUS))
    assert front[0].tolist() == (depth < ANCHOR).tolist()


@pytest.mark.parametrize("gain", [1.0, 2.0])
def test_signed_depth_monotone_through_focus_plane(gain):
    depth = np.concatenate([np.geomspace(0.35, 30.0, 3001), [ANCHOR]])
    _check_monotone_across_focus(depth, gain)


def test_monotone_check_catches_folding(monkeypatch):
    def folded(depth_m, anchor_m, *, gain, z_focus, z_far, front_nodes_dp, eps_m=1e-3):
        z = dio.diopter_equivalent_depth(
            depth_m, anchor_m, gain=gain, z_focus=z_focus, z_far=z_far, eps_m=eps_m)
        d = np.asarray(depth_m, dtype=np.float64)
        fr = np.isfinite(d) & (1.0 / np.maximum(d, eps_m) - 1.0 / anchor_m > 0)
        return z, fr, np.zeros_like(fr), {}

    monkeypatch.setattr(dio, "signed_equivalent_depth", folded)
    with pytest.raises(AssertionError):
        _check_monotone_across_focus(np.geomspace(0.35, 30.0, 301))


def test_guided_ramp_across_focus_stays_monotone():
    """Guided smoothing of a LiDAR step that straddles the anchor makes a
    ramp THROUGH the focus plane; the signed lookup of that ramp must stay
    monotone with one contiguous front run (no fold, no gap at focus)."""
    from summicron.depth.guided import smooth_lidar_staircase

    H, W = 16, 1024
    depth = np.full((H, W), 3.0, dtype=np.float32)
    depth[:, : W // 2] = 1.5
    guide = np.full((H, W), 0.5, dtype=np.float32)
    sm = smooth_lidar_staircase(depth, guide)
    row = sm[H // 2].astype(np.float64)
    assert row.min() < ANCHOR < row.max()
    assert np.any((row > 1.5 + 1e-3) & (row < 3.0 - 1e-3)), "no ramp formed"
    z_t, front, _b, _s = _signed(row[None, :])
    assert np.all(np.diff(z_t[0].astype(np.float64)) >= 0.0)
    f = front[0]
    # one contiguous front run on the near (left) side
    assert f[0] and not f[-1]
    assert int(np.count_nonzero(np.diff(f.astype(np.int8)))) == 1
    assert f.tolist() == (row < ANCHOR).tolist()


def test_nonfinite_zero_and_negative_depth():
    """NaN / +-inf are not front and keep today's value (E2). Zero and
    negative depth hit the 1e-3 m floor: they are FRONT, flagged beyond the
    nearest node (Q3), and the leaf does NOT clamp their z_t."""
    depth = np.array([[np.nan, np.inf, -np.inf, 0.0, -1.0, 1.0]], dtype=np.float64)
    z_t, front, beyond, st = _signed(depth)
    assert front.tolist() == [[False, False, False, True, True, True]]
    assert beyond.tolist() == [[False, False, False, True, True, False]]
    ref = dio.diopter_equivalent_depth(depth, ANCHOR, gain=1.0, z_focus=FOCUS, z_far=Z_FAR)
    assert z_t[0, :3].tobytes() == ref[0, :3].tobytes()
    assert np.all(z_t[0, :3] == np.float32(FOCUS))
    e_floor = 1.0 / 1e-3 - 1.0 / ANCHOR
    want = np.float32(1.0 / (1.0 / FOCUS + e_floor))
    assert z_t[0, 3] == want and z_t[0, 4] == want   # true value, not the node
    assert np.isfinite(z_t).all() and (z_t > 0).all()
    assert st["beyond_px"] == 2 and st["front_px"] == 3


def test_beyond_flag_follows_gain_times_offset():
    """beyond = gain*dp_s > max(nodes): the explicit gain pushes the same
    pixel past the nearest node."""
    dp = 1.2
    z = 1.0 / (1.0 / ANCHOR + dp)
    depth = np.array([[z]], dtype=np.float64)
    _z1, f1, b1, _ = _signed(depth, gain=1.0)
    _z2, f2, b2, _ = _signed(depth, gain=2.0)
    assert f1[0, 0] and f2[0, 0]
    assert not b1[0, 0] and b2[0, 0]


# ---------------------------------------------------------------------------
# 2. signed_tap_focus_shift (linear, Q5): side, wrap magnitude, beyond
# ---------------------------------------------------------------------------

def _linear_scene():
    d = np.full((9, 9), ANCHOR, dtype=np.float32)
    vals = {
        (0, 0): 1.5,                                   # front
        (0, 1): 2.5,                                   # back
        (0, 2): np.nextafter(np.float32(ANCHOR), np.float32(0)),  # hair front
        (0, 3): np.nextafter(np.float32(ANCHOR), np.float32(9)),  # hair back
        (0, 4): np.nan,
        (0, 5): 0.01,                                  # deep front (wraps far)
        (0, 6): -2000.0,                               # wrap hits the 1e3 clip
        (0, 7): 1.0,
    }
    for k, v in vals.items():
        d[k] = v
    return d


def _check_linear_polarity(nodes=FH2) -> None:
    d = _linear_scene()
    z_t, front, beyond, anchor = est.signed_tap_focus_shift(
        d, (0.5, 0.5), FOCUS, front_nodes_dp=np.asarray(nodes))
    folded, anchor0 = est.apply_tap_focus_shift(d, (0.5, 0.5), FOCUS)
    assert anchor == anchor0 == pytest.approx(ANCHOR)
    row = front[0].tolist()
    assert row[:8] == [True, False, True, False, False, True, True, True], row
    assert not front[1:].any()
    # back and NaN pixels are tobytes-equal to today's wrap
    keep = ~front
    assert z_t[keep].tobytes() == folded[keep].tobytes()
    # front pixels: nearer than focus, carrying today's wrapped magnitude
    mag_fold = 1.0 / FOCUS - 1.0 / folded[front].astype(np.float64)
    mag_sign = 1.0 / z_t[front].astype(np.float64) - 1.0 / FOCUS
    assert np.all(z_t[front] <= np.float32(FOCUS))
    assert np.allclose(mag_sign, mag_fold, rtol=1e-5, atol=1e-7)
    # nearer -> larger |dD| (0.01 m nearer than 1.0 m nearer than 1.5 m)
    m = {k: 1.0 / float(z_t[0, k]) - 1.0 / FOCUS for k in (0, 7, 5, 6)}
    assert m[0] < m[7] < m[5] < m[6]
    assert m[6] == pytest.approx(1.0 / FOCUS - 1.0 / 1e3, rel=1e-5)
    want_b = front & (1.0 / FOCUS - 1.0 / folded.astype(np.float64) > max(nodes))
    assert beyond.tolist() == want_b.tolist()


@pytest.mark.parametrize("nodes", [FH2, (0.1, 0.2)])
def test_linear_side_wrap_magnitude_and_beyond(nodes):
    _check_linear_polarity(nodes)
    if nodes == FH2:  # the wrap never exceeds 1.4276 D < +2.0 D
        _z, _f, b, _a = est.signed_tap_focus_shift(
            _linear_scene(), (0.5, 0.5), FOCUS, front_nodes_dp=np.asarray(FH2))
        assert not b.any()


def test_linear_polarity_check_catches_wrapped_folding(monkeypatch):
    real = est.signed_tap_focus_shift

    def folded(depth_m, tap, focus_target_m=0.7, fallback_percentile=2.0,
               front_nodes_dp=None):
        z, fr, be, a = real(depth_m, tap, focus_target_m, fallback_percentile,
                            front_nodes_dp)
        sh, _ = est.apply_tap_focus_shift(depth_m, tap, focus_target_m)
        return sh, fr, be, a   # today's wrap: front pixels on the far side

    monkeypatch.setattr(est, "signed_tap_focus_shift", folded)
    with pytest.raises(AssertionError):
        _check_linear_polarity()


# ---------------------------------------------------------------------------
# 3. front_slab_weights: rows are the c = -z partition, node order pinned
# ---------------------------------------------------------------------------

def _od_front_with_focus():
    return np.concatenate(([FOCUS], 1.0 / (1.0 / FOCUS + np.asarray(FH2))))


def test_front_weights_equal_compute_slab_weights_on_c_grid():
    """Independent oracle: today's compute_slab_weights over c = -z on
    [focus, f1..fF]; any off-by-one or reversed row order differs."""
    from summicron.render._front import front_slab_weights

    odw = _od_front_with_focus()
    z = np.concatenate([
        odw.astype(np.float32),                                   # on nodes
        np.float32(1.0) / (np.float32(1.0 / FOCUS)
                           + np.linspace(0.0, 2.0, 401, dtype=np.float32)),
    ]).astype(np.float32)[None, :]
    front = np.ones_like(z, dtype=bool)
    w, beyond = front_slab_weights(z, front, odw)
    assert not beyond.any()
    oracle = convolve.compute_slab_weights(-z, -odw.astype(np.float32))
    assert np.allclose(w, oracle, rtol=1e-6, atol=1e-7)
    # a pixel exactly at focus is pure row 0 (the shared focus delta)
    assert w[0, 0, 0] == 1.0 and not w[1:, 0, 0].any()
    # rows beyond the last node carry no weight and are flagged (Q3)
    zb = np.array([[np.float32(odw[-1]) * np.float32(0.9)]], dtype=np.float32)
    wb, bb = front_slab_weights(zb, np.ones_like(zb, dtype=bool), odw)
    assert bb.all() and not wb.any()
    # back pixels (front False) carry no front weight at all
    wn, bn = front_slab_weights(z, np.zeros_like(front), odw)
    assert not wn.any() and not bn.any()


def test_front_weights_refuse_a_back_pixel_labelled_front():
    from summicron.render._front import front_slab_weights

    z = np.array([[1.5]], dtype=np.float32)
    with pytest.raises(ValueError, match="farther than the focus"):
        front_slab_weights(z, np.ones_like(z, dtype=bool), _od_front_with_focus())


# ---------------------------------------------------------------------------
# 4. schema v2 rejections (load_tensor -> TensorValidationError)
# ---------------------------------------------------------------------------

def test_small_ring_tensor_loads(tmp_path):
    t = load_tensor(_write(tmp_path, _v2()))
    assert t["front"]["kernels"].shape == (R_S, F, HF, HF)
    assert t["signed"]["focus_index"] == 10


def test_missing_focus_index_rejected(tmp_path):
    d = _v2()
    del d["focus_index"]
    _reject(tmp_path, d, "focus_index")


@pytest.mark.parametrize("fi", [9, 11, 0, 22])
def test_off_by_one_focus_index_rejected(tmp_path, fi):
    d = _v2()
    d["focus_index"] = np.int64(fi)
    _reject(tmp_path, d, "focus_index")


def test_sign_flipped_signed_view_rejected(tmp_path):
    """-sd[::-1] is still ascending: only the focus-zero / consistency rules
    can catch a flipped sign convention."""
    d = _v2()
    d["signed_diopters"] = -np.asarray(d["signed_diopters"])[::-1].copy()
    _reject(tmp_path, d, "signed_diopters")


def test_swapped_signed_halves_rejected(tmp_path):
    d = _v2()
    sd = np.asarray(d["signed_diopters"])
    d["signed_diopters"] = np.concatenate([sd[11:], sd[10:11], sd[:10]])
    _reject(tmp_path, d, "signed_diopters")


def test_nonmonotonic_signed_diopters_rejected(tmp_path):
    d = _v2()
    sd = np.asarray(d["signed_diopters"]).copy()
    sd[12], sd[13] = sd[13], sd[12]
    d["signed_diopters"] = sd
    _reject(tmp_path, d, "ascending")


def test_negative_front_diopters_rejected(tmp_path):
    """Front nodes labelled on the BACK side (negative dD, farther than the
    focus) with self-consistent distances are rejected (E1)."""
    d = _v2()
    fd = -np.asarray(FH2, dtype=np.float64)[::-1].copy()
    d["front_signed_diopters"] = fd
    d["front_object_distances_m"] = 1.0 / (1.0 / FOCUS + fd)
    _reject(tmp_path, d, "front_signed_diopters")


@pytest.mark.parametrize("key,shape_fn", [
    ("kernels_front", lambda a: a[:, :-1]),
    ("front_defocus_ratios", lambda a: a[:-1]),
    ("front_object_distances_m", lambda a: np.concatenate([a, a[-1:] * 0.5])),
    ("signed_diopters", lambda a: a[:-1]),
    ("front_transmission", lambda a: a[:, :-1]),
])
def test_axis_length_mismatch_rejected(tmp_path, key, shape_fn):
    d = _v2()
    d[key] = np.ascontiguousarray(shape_fn(np.asarray(d[key])))
    _resha(d)
    _reject(tmp_path, d, "length|shape|axis")


def test_two_d_front_diopters_rejected_as_validation_error(tmp_path):
    d = _v2()
    d["front_signed_diopters"] = np.asarray(d["front_signed_diopters"])[None, :]
    _reject(tmp_path, d, "front_signed_diopters")


def test_swapped_sha_keys_rejected(tmp_path):
    d = _v2()
    d["kernels_sha256"], d["kernels_front_sha256"] = (
        d["kernels_front_sha256"], d["kernels_sha256"])
    _reject(tmp_path, d, "sha256")


def test_one_ulp_kernel_change_with_stale_sha_rejected(tmp_path):
    d = _v2()
    kf = np.asarray(d["kernels_front"]).copy()
    c = HF // 2
    kf[1, 5, c, c + int(RHO[5])] = np.nextafter(
        kf[1, 5, c, c + int(RHO[5])], np.float32(1))
    d["kernels_front"] = kf
    _reject(tmp_path, d, "kernels_front_sha256")


def test_non_delta_back_d0_rejected(tmp_path):
    d = _v2()
    k = np.asarray(d["kernels"]).copy()
    blob = np.zeros((HB, HB), dtype=np.float64)
    c = HB // 2
    blob[c - 1:c + 2, c - 1:c + 2] = 1.0 / 9.0
    k[:, 0] = blob.astype(np.float32)
    d["kernels"] = k
    _resha(d)
    _reject(tmp_path, d, "delta")


def _pad_to_front(k: np.ndarray) -> np.ndarray:
    out = np.zeros((HF, HF), dtype=np.float32)
    s = (HF - HB) // 2
    out[s:s + HB, s:s + HB] = k
    return out


@pytest.mark.parametrize("orient", ["identity", "flipud", "fliplr", "rot180"])
def test_back_copy_in_e10_orientation_rejected(tmp_path, orient):
    """Control for the gap tests below: the four E10 orientations of a back
    kernel, padded into the front box, are rejected."""
    f = {"identity": lambda a: a, "flipud": lambda a: a[::-1, :],
         "fliplr": lambda a: a[:, ::-1], "rot180": lambda a: a[::-1, ::-1]}[orient]
    d = _v2()
    kf = np.asarray(d["kernels_front"]).copy()
    kf[1, 4] = _pad_to_front(np.ascontiguousarray(f(np.asarray(d["kernels"])[1, 3])))
    d["kernels_front"] = kf
    _resha(d)
    _reject(tmp_path, d, "E10")


@pytest.mark.parametrize("orient", ["transpose", "rot90", "cross_r"])
def test_back_copy_outside_e10_orientations_rejected(tmp_path, orient):
    d = _v2()
    kb = np.asarray(d["kernels"])
    src = {"transpose": kb[1, 3].T, "rot90": np.rot90(kb[1, 3]),
           "cross_r": kb[0, 3]}[orient]
    # sanity: the planted kernel is none of the four E10 orientations of
    # any back kernel at r = 1 (otherwise the control test above covers it)
    for dd in range(1, kb.shape[1]):
        for g in (lambda a: a, lambda a: a[::-1], lambda a: a[:, ::-1],
                  lambda a: a[::-1, ::-1]):
            assert not np.allclose(g(kb[1, dd]), src, rtol=0, atol=1e-9)
    kf = np.asarray(d["kernels_front"]).copy()
    kf[1, 4] = _pad_to_front(np.ascontiguousarray(src))
    d["kernels_front"] = kf
    _resha(d)
    _reject(tmp_path, d, "E10")


def test_signed_view_sign_alignment(tmp_path):
    """Each signed index i holds the kernel of the node whose own distance
    gives signed_diopters[i]: back nodes negative, focus 0, front positive."""
    p = _write(tmp_path, _v2())
    t = load_tensor(p)
    raw = np.load(p)
    view = rk.signed_view(t)
    sd = np.asarray(raw["signed_diopters"])
    od = np.asarray(raw["object_distances_m"])
    fod = np.asarray(raw["front_object_distances_m"])
    for i in range(11 + F):
        if i < 10:
            d_idx = 10 - i
            assert sd[i] < 0
            assert np.isclose(1.0 / od[d_idx] - 1.0 / FOCUS, sd[i], atol=1e-9)
            assert np.array_equal(view[i], raw["kernels"][:, d_idx])
        elif i == 10:
            assert sd[i] == 0.0
            assert np.array_equal(view[i], raw["kernels"][:, 0])
        else:
            k = i - 11
            assert sd[i] > 0
            assert np.isclose(1.0 / fod[k] - 1.0 / FOCUS, sd[i], atol=1e-9)
            assert np.array_equal(view[i], raw["kernels_front"][:, k])


# ---------------------------------------------------------------------------
# 5. pipeline: which traced node renders a front pixel (FIXED SYNTHETIC ENTRY)
# ---------------------------------------------------------------------------

def _img(tmp_path: Path) -> Path:
    # a uniform background keeps the base energy gate meaningful (a lone
    # light on black trips it on the folded path, v1 included); the ring
    # measurement subtracts the background level
    u8 = np.full((NPIX, NPIX, 3), BG_U8, dtype=np.uint8)
    u8[LIGHT] = 255
    p = tmp_path / "in.png"
    Image.fromarray(u8, "RGB").save(p)
    return p


def _region_depth(z_region: float) -> np.ndarray:
    d = np.full((NPIX, NPIX), np.float32(z_region), dtype=np.float32)
    y, x = TAP_PX
    d[y - 1:y + 2, x - 1:x + 2] = np.float32(ANCHOR)
    return d


def _drive(tmp_path, monkeypatch, tensor_path=None, *, front_focus, depth,
           mapping="diopter", gain=1.0, lens=None):
    img = _img(tmp_path)
    monkeypatch.setattr(
        est, "extract_lidar_depth",
        lambda p, target_hw=None, **kw: depth.copy(),
    )
    opts = RenderOptions(
        image_path=img,
        tensor_path=None if tensor_path is None else Path(tensor_path),
        lens=lens,
        focus_xy=TAP,
        depth_source="lidar",
        depth_guided="off",
        depth_mapping=mapping,
        depth_gain=gain if mapping == "diopter" else "auto",
        hdr_source="none",
        tonemap="ci",
        front_focus=front_focus,
        back_blend="legacy",      # s37 REPIN: the oracle below models the 0.5.3 (legacy) slab weights
        box_parity="legacy",
        save=False,
        return_linear=True,
        out_dir=tmp_path / "out",
    )
    buf = io.StringIO()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with contextlib.redirect_stdout(buf):
            res = render_image(opts)
    return res, buf.getvalue(), [str(m.message) for m in rec]


def _ring_fractions(lin: np.ndarray) -> tuple[np.ndarray, float]:
    lin = np.asarray(lin, dtype=np.float64)
    bg = np.median(lin.reshape(-1, 3), axis=0)
    e = (lin - bg).sum(axis=2)
    yy, xx = np.mgrid[0:NPIX, 0:NPIX]
    dist = np.hypot(yy - LIGHT[0], xx - LIGHT[1])
    tot = np.array([e[np.abs(dist - RHO[j]) <= 1.5].sum() for j in range(F)])
    s = float(tot.sum())
    return (tot / s if s > 0 else tot), s


def _expected_rows(z_t: float) -> np.ndarray:
    """Front-row weights for a uniform front region at signed z_t, with the
    ruled Q3 clamp; oracle = today's compute_slab_weights on c = -z."""
    odw = _od_front_with_focus().astype(np.float32)
    z = np.float32(min(np.float32(z_t), np.float32(FOCUS)))
    if z < odw[-1]:
        z = odw[-1]           # Q3: clamp to the nearest front node
    w = convolve.compute_slab_weights(np.array([[-z]], dtype=np.float32), -odw)
    return w[:, 0, 0].astype(np.float64)


def _check_rings(lin: np.ndarray, z_t: float, tol: float = 0.05) -> None:
    rows = _expected_rows(z_t)
    node = rows[1:]
    assert node.sum() > 0
    want = node / node.sum()
    got, s = _ring_fractions(lin)
    assert s > 0, "no spread energy at any traced front ring radius"
    assert np.max(np.abs(got - want)) <= tol, (np.round(got, 3), np.round(want, 3))


def _z_signed(dp: float, gain: float = 1.0) -> float:
    return float(np.float32(1.0 / (1.0 / FOCUS + gain * dp)))


def _depth_at(dp: float) -> float:
    return 1.0 / (1.0 / ANCHOR + dp)


@pytest.fixture
def v2_path(tmp_path):
    return _write(tmp_path, _v2(), "v2.npz")


def test_front_region_renders_with_the_traced_node_rings(tmp_path, monkeypatch, v2_path):
    dp = FH2[4] * 1.03          # a little past the +0.6 D node
    res, out, _w = _drive(tmp_path, monkeypatch, v2_path, front_focus=True,
                          depth=_region_depth(_depth_at(dp)))
    assert any(ln.startswith("  front-pass:") for ln in out.splitlines())
    _check_rings(res.output_linear, _z_signed(dp))
    # discriminator: the folded render (switch OFF) has none of the rings
    off, _o, _w2 = _drive(tmp_path, monkeypatch, v2_path, front_focus=False,
                          depth=_region_depth(_depth_at(dp)))
    with pytest.raises(AssertionError):
        _check_rings(off.output_linear, _z_signed(dp))


def test_ring_check_catches_reversed_front_node_order(tmp_path, monkeypatch, v2_path):
    real = convolve.load_tensor

    def reversed_front(path):
        t = real(path)
        if t.get("front") is not None:
            t["front"]["kernels"] = np.ascontiguousarray(
                t["front"]["kernels"][:, ::-1])
        return t

    monkeypatch.setattr(convolve, "load_tensor", reversed_front)
    dp = FH2[4] * 1.03
    res, _o, _w = _drive(tmp_path, monkeypatch, v2_path, front_focus=True,
                         depth=_region_depth(_depth_at(dp)))
    with pytest.raises(AssertionError):
        _check_rings(res.output_linear, _z_signed(dp))


def test_ring_check_catches_off_by_one_front_node(tmp_path, monkeypatch, v2_path):
    real = convolve.load_tensor

    def shifted(path):
        t = real(path)
        if t.get("front") is not None:
            k = t["front"]["kernels"]
            t["front"]["kernels"] = np.ascontiguousarray(
                np.concatenate([k[:, 1:], k[:, -1:]], axis=1))
        return t

    monkeypatch.setattr(convolve, "load_tensor", shifted)
    dp = FH2[4] * 1.03
    res, _o, _w = _drive(tmp_path, monkeypatch, v2_path, front_focus=True,
                         depth=_region_depth(_depth_at(dp)))
    with pytest.raises(AssertionError):
        _check_rings(res.output_linear, _z_signed(dp))


def test_ring_check_catches_inverted_front_mask(tmp_path, monkeypatch, v2_path):
    real = dio.signed_equivalent_depth

    def inverted(depth_m, anchor_m, **kw):
        z, fr, be, st = real(depth_m, anchor_m, **kw)
        zf = dio.diopter_equivalent_depth(
            depth_m, anchor_m, gain=kw["gain"], z_focus=kw["z_focus"],
            z_far=kw["z_far"])
        return zf, np.zeros_like(fr), np.zeros_like(be), st

    monkeypatch.setattr(dio, "signed_equivalent_depth", inverted)
    dp = FH2[4] * 1.03
    res, _o, _w = _drive(tmp_path, monkeypatch, v2_path, front_focus=True,
                         depth=_region_depth(_depth_at(dp)))
    with pytest.raises(AssertionError):
        _check_rings(res.output_linear, _z_signed(dp))


def test_beyond_nearest_node_is_clamped_printed_and_rendered_at_the_node(
        tmp_path, monkeypatch, v2_path):
    dp = 3.0                    # past the +2.0 D nearest node
    res, out, _w = _drive(tmp_path, monkeypatch, v2_path, front_focus=True,
                          depth=_region_depth(_depth_at(dp)))
    n_front = NPIX * NPIX - 9
    lines = out.splitlines()
    ff = [ln for ln in lines if ln.startswith("  front-focus:")]
    assert len(ff) == 1 and f"front_px={n_front} " in ff[0]
    assert "beyond_nearest_node=100.000%" in ff[0]
    notes = [ln for ln in lines if ln.startswith("  note:") and "clamped" in ln]
    assert len(notes) == 1 and notes[0].startswith(f"  note: {n_front} front px")
    _check_rings(res.output_linear, _z_signed(dp))
    got, _s = _ring_fractions(res.output_linear)
    assert got[-1] > 0.4 and got[:F - 2].sum() < 0.05   # the nearest nodes only


def test_explicit_gain_scales_the_front_offset(tmp_path, monkeypatch, v2_path):
    dp = FH2[4] * 1.03 / 2.0
    res, _o, _w = _drive(tmp_path, monkeypatch, v2_path, front_focus=True,
                         depth=_region_depth(_depth_at(dp)), gain=2.0)
    _check_rings(res.output_linear, _z_signed(dp, gain=2.0))


def test_gain_auto_is_physical_one_on_the_front_side(tmp_path, monkeypatch, v2_path):
    depth = _region_depth(_depth_at(FH2[4] * 1.03))
    a, sa, _wa = _drive(tmp_path, monkeypatch, v2_path, front_focus=True,
                        depth=depth, gain="auto")
    b, sb, _wb = _drive(tmp_path, monkeypatch, v2_path, front_focus=True,
                        depth=depth, gain=1.0)
    assert a.output_linear.tobytes() == b.output_linear.tobytes()
    fa = [ln for ln in sa.splitlines() if ln.startswith("  front-focus:")]
    fb = [ln for ln in sb.splitlines() if ln.startswith("  front-focus:")]
    assert fa == fb and len(fa) == 1


def test_linear_mapping_front_region_uses_front_rings(tmp_path, monkeypatch, v2_path):
    """Q5 signed linear: a pixel delta metres nearer than the anchor takes the
    FRONT node at the wrapped magnitude 1/f - 1/(f + delta)."""
    target = FH2[4] * 1.03
    delta = 1.0 / (1.0 / FOCUS - target) - FOCUS
    z_depth = np.float32(ANCHOR - delta)
    res, out, _w = _drive(tmp_path, monkeypatch, v2_path, front_focus=True,
                          depth=_region_depth(float(z_depth)), mapping="linear")
    assert any(ln.startswith("  front-focus:") for ln in out.splitlines())
    raw = np.float32(z_depth) + np.float32(FOCUS - ANCHOR)
    shifted = np.clip(np.float32(2.0 * FOCUS) - raw, np.float32(FOCUS), np.float32(1e3))
    mag = 1.0 / FOCUS - 1.0 / float(shifted)
    _check_rings(res.output_linear, float(np.float32(1.0 / (1.0 / FOCUS + mag))))


def _assert_same(a, b, sa, sb, wa, wb):
    assert a.output_linear.tobytes() == b.output_linear.tobytes()
    assert a.output_u8.tobytes() == b.output_u8.tobytes()
    assert sa.count(U2_NOTE) == 1  # s39 U2: ON (sa) prints exactly one extra note line
    assert sa.replace(U2_NOTE + "\n", "", 1) == sb
    assert wa == wb


@pytest.mark.parametrize("mapping", ["linear", "diopter"])
def test_v1_tensor_switch_on_equals_off_with_wrap(tmp_path, monkeypatch, mapping):
    """v1 file (same back bytes), front region (+ NaN pixels under diopter),
    linear wrap and diopter: switch ON is byte-identical to OFF (pixels, u8, stdout, warnings)."""
    p = _write(tmp_path, _v1_base(), "v1.npz")
    depth = _region_depth(1.2)
    if mapping == "diopter":
        # NaN depth maps to the focus under diopter; under linear it reaches
        # today's NaN output gate (base behaviour, v1 too), so linear runs
        # without holes
        depth[100, 100] = np.nan
    on, so, wo = _drive(tmp_path, monkeypatch, p, front_focus=True,
                        depth=depth, mapping=mapping)
    off, sf, wf = _drive(tmp_path, monkeypatch, p, front_focus=False,
                         depth=depth, mapping=mapping)
    _assert_same(on, off, so, sf, wo, wf)
    assert "front-focus" not in so and "front-pass" not in so


_V2_ONLY_KEYS = ("kernels_front", "front_signed_diopters", "front_object_distances_m",
                 "front_defocus_ratios", "front_kernel_box", "signed_diopters", "focus_index",
                 "kernels_front_sha256", "front_transmission", "front_transmission_nominal_disc",
                 "front_pixel_pitch_um", "front_build")


def _shipped_as_v1(tmp_path: Path, lens: str) -> Path:
    """The shipped artifact's back block as a schema 1.0 file (REPIN: the shipped
    files are schema 2.0 now, so the v1 fold is exercised on a stripped copy)."""
    from summicron.render._artifacts import default_tensor_path

    with np.load(default_tensor_path(lens), allow_pickle=False) as z:
        d = {k: z[k] for k in z.files if k not in _V2_ONLY_KEYS}
    d["schema_version"] = np.array("1.0")
    return _write(tmp_path, d, f"shipped_v1_{lens}.npz")


@pytest.mark.parametrize("lens", ["35", "50"])
def test_shipped_v1_lens_switch_on_equals_off(tmp_path, monkeypatch, lens):
    """Both shipped lenses stripped to their v1 back block: switch ON == OFF on a
    scene with front pixels. The shipped (schema 2.0) files themselves differ ON vs OFF."""
    depth = _region_depth(1.2)
    p1 = _shipped_as_v1(tmp_path, lens)
    on, so, wo = _drive(tmp_path, monkeypatch, p1, front_focus=True, depth=depth)
    off, sf, wf = _drive(tmp_path, monkeypatch, p1, front_focus=False, depth=depth)
    _assert_same(on, off, so, sf, wo, wf)
    assert "front-focus" not in so
    on2, so2, _ = _drive(tmp_path, monkeypatch, None, front_focus=True, depth=depth, lens=lens)
    off2, _sf2, _ = _drive(tmp_path, monkeypatch, None, front_focus=False, depth=depth, lens=lens)
    assert "front-focus" in so2
    assert on2.output_linear.tobytes() != off2.output_linear.tobytes()


def test_v2_switch_on_nan_pixels_not_front(tmp_path, monkeypatch, v2_path):
    """NaN depth is never front (E2): a v2 front-free scene with NaN holes and
    the switch ON equals the v1 render of the same back bytes, switch OFF."""
    p1 = _write(tmp_path, _v1_base(), "v1.npz")
    depth = np.full((NPIX, NPIX), np.float32(3.0), dtype=np.float32)
    y, x = TAP_PX
    depth[y - 1:y + 2, x - 1:x + 2] = np.float32(ANCHOR)
    depth[40:44, 90:94] = np.nan
    on, so, wo = _drive(tmp_path, monkeypatch, v2_path, front_focus=True, depth=depth)
    off, sf, wf = _drive(tmp_path, monkeypatch, p1, front_focus=False, depth=depth)
    assert on.output_linear.tobytes() == off.output_linear.tobytes()
    assert on.output_u8.tobytes() == off.output_u8.tobytes()
    assert "front-focus" not in so and "front-pass" not in so
    assert wo == wf
