"""s35 A5/B3: the front pass through the FIXED SYNTHETIC ENTRY — E6 lines,
E7 guard, Q3/Q5 on the switch.

Re-derived for B3 (locked-spec-s35-composite.md §2.1-2.7): the Tier A output
splice is GONE — the front layers now composite OVER the subject on the
support S (band max(pf,pb)+1). Two model-level consequences are asserted
here:

* at a front pixel whose only front source is ITSELF (single light), V2
  restored the sharp value (out == img). Since B4 (V2c, OB-1 ii) the light
  pixel also carries the front-kernel INPAINT of its behind neighbours, so
  it equals the independent V2c truth instead (no longer img);
* the disc spill lives on the S ring (back pixels inside the band), so the
  ring pixels are compared against the INDEPENDENT float64 scatter truth
  (``tests/fixtures/front_expect`` weights + ``front_truth``), and the
  front-vs-folded discriminators moved from the light pixel to the ring.

The α-snap discriminators (Q2c-b back curve vs the rejected distance-space
interp) moved the same way: at a single-source light pixel α cancels in the
ratio, on the ring it does not.
"""
from __future__ import annotations

import contextlib
import io
import re
import warnings
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from summicron.render import convolve
from summicron.render.api import RenderOptions, render_image
from tests.fixtures import front_expect as fx
from tests.fixtures import front_truth as ft
from tests.fixtures.synthetic_tensor_v2 import (
    FRONT_DIOPTERS,
    H_BACK,
    H_FRONT,
    write_synthetic_tensor_v2,
)

N = 96
ANCHOR = 2.0
FOCUS = 0.7
CORPUS_REF = 5712


# ---------------------------------------------------------------------------
# scene helpers
# ---------------------------------------------------------------------------

def _write_img(tmp_path: Path, light_yx=None, n: int = N) -> Path:
    """Deterministic dark image; optional one bright point-light pixel."""
    rng = np.random.default_rng(11)
    u8 = np.full((n, n, 3), 1, dtype=np.uint8)
    u8 += rng.integers(0, 6, (n, n, 3), dtype=np.uint8)
    if light_yx is not None:
        u8[int(light_yx[0]), int(light_yx[1])] = 102
    img = tmp_path / "in.png"
    Image.fromarray(u8, "RGB").save(img)
    return img


def _scene_depth(*, light_dp: float, light_yx, n: int = N) -> np.ndarray:
    """Depth flat at ANCHOR with the light pixel at the depth producing
    diopter offset ``light_dp`` FRONT of the anchor (E1: front is positive)."""
    depth = np.full((n, n), ANCHOR, dtype=np.float32)
    depth[int(light_yx[0]), int(light_yx[1])] = np.float32(
        1.0 / (1.0 / ANCHOR + light_dp)
    )
    return depth


def _drive(tmp_path, monkeypatch, tensor_path, *, front_focus, depth,
           mapping="diopter", depth_scale=1.0, light_yx=None, n: int = N):
    from summicron.depth import estimate as est

    _write_img(tmp_path, light_yx=light_yx, n=n)
    img_path = tmp_path / "in.png"
    monkeypatch.setattr(
        est, "extract_lidar_depth",
        lambda p, target_hw=None, **kw: depth.copy(),
    )
    opts = RenderOptions(
        image_path=img_path,
        tensor_path=Path(tensor_path),
        focus_xy=(0.5, 0.5),
        depth_source="lidar",
        depth_guided="off",
        depth_mapping=mapping,
        depth_gain=1.0 if mapping == "diopter" else "auto",
        hdr_source="none",
        tonemap="ci",
        front_focus=front_focus,
        back_blend="legacy",      # s37 REPIN: the oracle models the 0.5.3 (legacy) blend and box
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
    return res, buf.getvalue(), [str(m) for m in rec]


def _front_npz(tmp_path):
    return write_synthetic_tensor_v2(tmp_path / "v2.npz")


def _lines_after(out: str, marker: str) -> list[str]:
    lines = out.splitlines()
    idx = [i for i, l in enumerate(lines) if l.startswith(marker)]
    assert idx, f"marker {marker!r} not in stdout:\n{out}"
    return lines[idx[-1] + 1:]


# ---------------------------------------------------------------------------
# E6: exact lines, and NOTHING on front-free scenes
# ---------------------------------------------------------------------------

def _front_focus_line(n_px: int, total_px: int, max_dp: float, F: int,
                      beyond_frac: float) -> str:
    return (
        f"  front-focus: signed (schema 2.0), front_px={n_px} "
        f"({100.0 * n_px / total_px:.3f}%), max_dp={max_dp:.3f} D, "
        f"front_nodes={F}, beyond_nearest_node="
        f"{100.0 * beyond_frac:.3f}%"
    )


def test_e6_front_scene_exact_lines_and_positions(tmp_path, monkeypatch):
    v2 = _front_npz(tmp_path)
    yx = (24, 24)
    depth = _scene_depth(light_dp=0.1, light_yx=yx)
    res, out, warns = _drive(tmp_path, monkeypatch, v2,
                             front_focus=True, depth=depth, light_yx=yx)
    # exactly one lookup line, right after the diopter: line
    after = _lines_after(out, "  diopter:")
    assert after[0] == _front_focus_line(1, N * N, 0.100, len(FRONT_DIOPTERS), 0.0)
    # exactly one pass line, right after the alpha-blend line; the ONE new
    # composite line (§2.7) sits DIRECTLY after it (G-B9)
    ap = _lines_after(out, "  α-blend:")
    front_pass_lines = [l for l in out.splitlines()
                        if l.startswith("  front-pass:")]
    front_comp_lines = [l for l in out.splitlines()
                        if l.startswith("  front-composite:")]
    assert len(front_pass_lines) == 1
    assert ap[0] == front_pass_lines[0]
    assert re.fullmatch(
        r"  front-pass: active_front_slabs=\d+/12, K=\d+", front_pass_lines[0]
    )
    assert len(front_comp_lines) == 1
    lines = out.splitlines()
    i_fp = lines.index(front_pass_lines[0])
    assert lines[i_fp + 1] == front_comp_lines[0], (
        "front-composite: must sit directly after front-pass:")
    assert re.fullmatch(
        r"  front-composite: front_px=\d+\.\d{3}%, front_slabs=\d+/12, "
        r"coverage_min=\d+\.\d{4}, front_energy_ratio=\d+\.\d{4}",
        front_comp_lines[0],
    ), front_comp_lines[0]
    assert "note:" not in front_pass_lines[0]
    assert not any("front" in w.lower() for w in warns)
    assert res.output_u8.shape == (N, N, 3)


def test_e6_front_free_scene_prints_nothing_new(tmp_path, monkeypatch):
    v2 = _front_npz(tmp_path)
    depth = np.full((N, N), ANCHOR, dtype=np.float32)
    res, out, warns = _drive(tmp_path, monkeypatch, v2,
                             front_focus=True, depth=depth)
    assert "front-focus" not in out
    assert "front-pass" not in out
    assert "front-composite" not in out
    assert "note:" not in out
    assert not any("front" in w.lower() for w in warns)


# ---------------------------------------------------------------------------
# B3 composite correctness against the independent float64 scatter truth
# ---------------------------------------------------------------------------

def _front_weights_and_alpha(v2, zt_val, *, dmap_mode="back_curve"):
    """(w_f row list, alpha) for ONE front pixel at z_t — the Q3 clamp and
    the pou rows mirror the render's node arithmetic EXACTLY (float32 grids);
    the KERNEL / CONVOLUTION / WEIGHT SHAPE stays the independent part
    (fx.pou_weights; the §2.2 source-side weights + §2.3 scatter are the
    INDEPENDENT float64 implementation in front_truth, never the renderer).

    ``dmap_mode``: ``"back_curve"`` is the RULED Q2c-b semantics (the back
    defocus curve at |dD|, linear extrapolation past the last node);
    ``"distance"`` reproduces the REJECTED distance-space interp for the
    discriminator test only.
    """
    raw = np.load(v2)
    od_front = np.asarray(raw["front_object_distances_m"], dtype=np.float64)
    labels = np.asarray(raw["front_defocus_ratios"], dtype=np.float64)
    lbl0 = float(np.asarray(raw["defocus_ratios"], dtype=np.float64)[0])
    od_f_wf = np.concatenate(([FOCUS], od_front))
    zt = np.minimum(np.float32(zt_val), np.float32(FOCUS))
    odw = od_f_wf.astype(np.float32)
    gridf = -odw
    if -zt > gridf[-1]:  # beyond the nearest node -> Q3 clamp
        zt = odw[-1]
    rows = fx.pou_weights(float(-zt), gridf)
    if dmap_mode == "distance":
        lbl_c = np.concatenate((np.asarray([lbl0]), labels))
        grid_c = -od_f_wf.astype(np.float64)
        dmap_f = float(np.interp(-float(np.float64(zt)), grid_c, lbl_c))
    else:
        odp = np.asarray(raw["object_distances_m"], dtype=np.float64)
        rat = np.asarray(raw["defocus_ratios"], dtype=np.float64)
        xb = np.abs(1.0 / odp - 1.0 / FOCUS)
        dpv = max(0.0, float(1.0 / np.float64(zt) - 1.0 / FOCUS))
        dmap_f = float(np.interp(dpv, xb, rat))
        if dpv > xb[-1]:
            dmap_f = float(rat[-1] + (dpv - xb[-1])
                           * (rat[-1] - rat[-2]) / (xb[-1] - xb[-2]))
    alpha = float(np.cos(0.5 * np.pi * min(
        dmap_f / convolve.D_KNEE_LAYERED, 1.0)) ** 2)
    return zt, rows, alpha


def _composite_truth(v2, img_lin, yx, rows, alpha):
    """The B3 truth on the WHOLE frame for a single front light: §2.2
    source-side omega + the §2.3 float64 scatter + the §2.5 composite
    (front_truth, independent implementation)."""
    raw = np.load(v2)
    F = len(FRONT_DIOPTERS)
    mask = np.zeros(img_lin.shape[:2], dtype=bool)
    mask[yx] = True
    omega = np.zeros((F + 1,) + img_lin.shape[:2], dtype=np.float64)
    w_row = {int(j): float(wv) for (j, wv) in rows}
    omega[0][yx] = alpha + (1.0 - alpha) * w_row.get(0, 0.0)
    for j in range(1, F + 1):
        omega[j][yx] = (1.0 - alpha) * w_row.get(j, 0.0)
    kf = np.asarray(raw["kernels_front"], dtype=np.float32)
    kf_all = np.zeros((kf.shape[0], F + 1) + kf.shape[2:], dtype=np.float32)
    kf_all[:, 1:] = kf
    kf_all[:, 0, kf.shape[-1] // 2, kf.shape[-1] // 2] = 1.0  # shared delta
    radial, wedge, _ = fx.radial_and_wedge(*img_lin.shape[:2])
    rc = fx.r_centers(raw["radial_edges"])
    ps = max(img_lin.shape[:2]) / CORPUS_REF
    C_F, A_F = ft.scatter_layers(
        img_lin, omega, kf_all, box=H_FRONT, pix_scale=ps,
        radial_frac_map=radial, r_centers=rc, wedge_idx=wedge,
    )
    # band: front K zooms to 3 at this scale (pf=1); back K=3 (pb=1)
    fb_k = max(3, int(round(H_FRONT * ps)) | 1)
    bb_k = max(3, int(round(H_BACK * ps)) | 1)
    from scipy.ndimage import binary_dilation
    S = binary_dilation(mask, structure=np.ones((3, 3), dtype=bool),
                        iterations=max(fb_k, bb_k) // 2 + 1)
    # B4 V2c: the OB-1 (ii) front-kernel inpaint of the BEHIND pixels with
    # the OB-15 continuous mask u = 1 - m*(1 - a_f) (RULINGS 2026-11-20)
    # at the light's own node rows, the continuous OB-10 ramp.
    w_f64 = np.zeros((F + 1,) + img_lin.shape[:2], dtype=np.float64)
    for j, wv in w_row.items():
        w_f64[j][yx] = wv
    B_i, cov_i = ft.inpaint(
        img_lin, mask, omega, w_f64, kf_all,
        a_f=np.where(mask, alpha, 1.0).astype(np.float64),
        box=H_FRONT, pix_scale=ps,
        radial_frac_map=radial, r_centers=rc, wedge_idx=wedge,
    )
    return ft.composite(img_lin.astype(np.float64), C_F, A_F, mask, S,
                        v2c=True, B_i=B_i, cov_i=cov_i), S


def _img_lin_from_file(img_path: Path) -> np.ndarray:
    u8 = np.asarray(Image.open(img_path).convert("RGB"))
    return fx.srgb_to_linear(u8.astype(np.float32) / 255.0)


def _leaf_zt(depth):
    """The EXACT float32 signed z_t the pipeline feeds the front pass
    (A4 leaf; the weight/convolution expectation stays independent)."""
    from summicron.depth.diopter import signed_equivalent_depth

    z_t, front, beyond, _stats = signed_equivalent_depth(
        depth, ANCHOR, gain=1.0, z_focus=FOCUS, z_far=20.0,
        front_nodes_dp=np.asarray(FRONT_DIOPTERS, dtype=np.float64),
    )
    return z_t, front, beyond


def test_front_point_light_equals_direct_front_convolution(tmp_path, monkeypatch):
    """A front point light renders as the normalised single-source scatter
    (rtol 1e-6, front_truth): at the light the value restores to img, on the
    S ring the spill matches the independent truth; outside S byte-identity
    to the folded back pass. Folded-vs-front now discriminates ON THE RING
    (at 96 px every kernel zooms to a K=3 near-delta, so the light pixel
    itself is sharp in both paths — see the block below)."""
    v2 = _front_npz(tmp_path)
    yx = (24, 24)
    depth = _scene_depth(light_dp=0.1, light_yx=yx)
    res, out, _w = _drive(tmp_path, monkeypatch, v2, front_focus=True,
                          depth=depth, light_yx=yx)
    lin_on = res.output_linear
    img_lin = _img_lin_from_file(tmp_path / "in.png")
    zt_arr, _front, _beyond = _leaf_zt(depth)
    zt_front = float(zt_arr[yx[0], yx[1]])
    _zt, rows, alpha = _front_weights_and_alpha(v2, zt_front)
    truth, S = _composite_truth(v2, img_lin, yx, rows, alpha)
    # the light pixel: B4 V2c — the front-kernel inpaint of its behind
    # neighbours enters, so it equals the independent V2c truth there
    # (V2 restored img exactly; the V2c value differs from img by the
    # inpaint share, printed below).
    got = lin_on[yx[0], yx[1]]
    print("light pixel: V2c", got, "truth", truth[yx[0], yx[1]],
          "img", img_lin[yx[0], yx[1]])
    assert np.allclose(got, truth[yx[0], yx[1]], rtol=1e-6, atol=0.0), got
    # the whole frame against the independent composite truth on S
    err = float(ft.e_metric(lin_on, truth)[S].max())
    assert err <= 1e-6, err
    # outside S the back pass is untouched (front-free pixels stay sharp)
    mask_out = ~S
    assert np.allclose(lin_on[mask_out], img_lin[mask_out],
                       rtol=1e-6, atol=0.0)

    # the folded render at the SAME |dp|: no front lines, and the RING is
    # the discriminator — the composite spills light onto the S ring, the
    # folded pass (depth below the back grid -> slab 0 delta) does not.
    res_off, out_off, _w2 = _drive(tmp_path, monkeypatch, v2,
                                   front_focus=False, depth=depth,
                                   light_yx=yx)
    assert "front-focus" not in out_off
    yy, xx = np.mgrid[:N, :N]
    cheb = np.maximum(np.abs(yy - yx[0]), np.abs(xx - yx[1]))
    ring = S & (cheb == 1)
    assert ring.any()
    on_ring = lin_on[ring]
    off_ring = res_off.output_linear[ring]
    assert not np.allclose(on_ring, off_ring, rtol=1e-6, atol=2e-6), (
        "the S-ring spill must be distinguishable from the folded pass")
    assert on_ring.tobytes() != off_ring.tobytes()
    assert "  front-pass: active_front_slabs=1/12," in out
    assert "front-pass" not in out_off


def test_front_point_light_matches_direct_convolution_node_f12(tmp_path, monkeypatch):
    """The nearest (largest-ΔD) node F exercises the outer front kernels and
    proves the front block is used in FILE ORDER (node 12 == ΔD 2.0 D): the
    ring spill matches the independent truth of rows 11 AND 12 (never a
    reused or mirrored other-row set)."""
    v2 = _front_npz(tmp_path)
    dp = FRONT_DIOPTERS[-1]  # 2.0 D
    yx = (24, 24)
    depth = _scene_depth(light_dp=dp, light_yx=yx)
    res, out, _w = _drive(tmp_path, monkeypatch, v2, front_focus=True,
                          depth=depth, light_yx=yx)
    zt_arr, _f, _b = _leaf_zt(depth)
    zt_front = float(zt_arr[yx[0], yx[1]])
    # cross-check the leaf against the ruled formula (front is positive, E1)
    assert abs(zt_front - 1.0 / (1.0 / FOCUS + dp)) < 1e-6
    img_lin = _img_lin_from_file(tmp_path / "in.png")
    _zt, rows, alpha = _front_weights_and_alpha(v2, zt_front)
    truth, S = _composite_truth(v2, img_lin, yx, rows, alpha)
    err = float(ft.e_metric(res.output_linear, truth)[S].max())
    assert err <= 1e-6, err
    # file order: rows 11 and 12 at 0.5/0.5 (node-boundary plateau pair)
    assert sorted(int(j) for (j, _wv) in rows) == [11, 12]
    assert "front-pass:" in out
    assert "front-composite:" in out
    ff = [l for l in out.splitlines() if l.startswith("  front-focus:")]
    assert len(ff) == 1 and "beyond_nearest_node=0.000%" in ff[0]
    assert "note:" not in out


def test_front_dmap_offnode_is_back_curve_in_abs_dD(tmp_path, monkeypatch):
    """Q2c-b pins the snap dmap to the BACK CURVE AT |ΔD| (ray_kernel.
    front_labels_from_back_curve): between nodes the distance-space interp
    differs (lens 35: at 0.15 D, 0.037252 vs the ruled 0.036864; alpha
    0.6943 vs 0.7002). Under B3 the α enters through the SOURCE-side ω split
    (§2.2), so the discriminator is the S ring (at a single-source light
    pixel α cancels in the ratio): the ring must match the ruled truth and
    NOT the distance-space truth."""
    v2 = _front_npz(tmp_path)
    yx = (24, 24)
    depth = _scene_depth(light_dp=0.15, light_yx=yx)  # between nodes 0.1/0.2
    res, out, _w = _drive(tmp_path, monkeypatch, v2, front_focus=True,
                          depth=depth, light_yx=yx)
    assert "front-focus: signed" in out
    img_lin = _img_lin_from_file(tmp_path / "in.png")
    zt_arr, _f, _b = _leaf_zt(depth)
    zt_front = float(zt_arr[yx[0], yx[1]])
    _zt, rows, _a = _front_weights_and_alpha(v2, zt_front)
    truth, S = _composite_truth(v2, img_lin, yx, rows, _a)
    with np.errstate(invalid="ignore"):
        err = float(ft.e_metric(res.output_linear, truth)[S].max())
    assert err <= 1e-6, err
    _zt2, _rows2, alpha_d = _front_weights_and_alpha(
        v2, zt_front, dmap_mode="distance")
    assert abs(alpha_d - _a) > 1e-4, "the two interps agree — no discrimination"
    truth_d, S_d = _composite_truth(v2, img_lin, yx, _rows2, alpha_d)
    ring = np.zeros(S.shape, dtype=bool)
    yy, xx = np.mgrid[:N, :N]
    cheb = np.maximum(np.abs(yy - yx[0]), np.abs(xx - yx[1]))
    ring[cheb == 1] = True
    d_ruled = float(np.max(np.abs(res.output_linear[ring] - truth[ring])))
    d_dist = float(np.max(np.abs(res.output_linear[ring] - truth_d[ring])))
    assert d_ruled <= 2e-6, d_ruled
    assert d_dist > 1e-5, (
        "distance-space dmap interp would be indistinguishable here — the "
        f"case no longer discriminates (d_dist={d_dist})")


def test_printed_beyond_mask_equals_front_pass_clamp_set(tmp_path):
    """The E6 fraction is printed from the SAME predicate that drives the
    Q3 clamp — ``front_slab_weights``' float32 ``beyond`` (``c > grid[-1]``
    after ``np.minimum(z_t, focus)``) — never from the leaf's float64
    ``gain*dp_s > max(nodes)``, which can disagree by one ulp when ``z_t``
    collapses onto the last node (a pixel printed "clamped" but not
    clamped). Dense float32 neighbourhood of the last node, pixel-by-pixel
    equality."""
    from summicron.render._front import front_slab_weights
    from summicron.render.convolve import _front_beyond_slab

    v2 = _front_npz(tmp_path)
    raw = np.load(v2)
    focus_od = float(np.asarray(raw["object_distances_m"])[0])
    od_front = np.asarray(raw["front_object_distances_m"], dtype=np.float64)
    od_f_wf = np.concatenate(([focus_od], od_front))
    last = np.float32(float(od_front[-1]))
    below = [last]
    for _ in range(8):
        below.append(np.nextafter(below[-1], np.float32(0.0)))
    above = [last]
    for _ in range(8):
        above.append(np.nextafter(above[-1], np.float32(10.0)))
    zs = np.array(below[::-1] + above[1:], dtype=np.float32)
    n = int(zs.size)
    front = np.ones((1, n), dtype=bool)
    z_t = zs[None, :]
    zt_pre = np.minimum(z_t, np.float32(focus_od))
    _w, slab_beyond = front_slab_weights(zt_pre, front, od_f_wf)
    helper = _front_beyond_slab(z_t, front, focus_od, od_front)
    assert np.array_equal(helper, slab_beyond)
    # and the mask is genuinely non-trivial on this grid (both sides present)
    assert slab_beyond.any() and not slab_beyond.all()


# ---------------------------------------------------------------------------
# Q3: beyond the largest front node -> clamp to it, printed fraction
# ---------------------------------------------------------------------------

def test_beyond_node_clamps_and_prints_note(tmp_path, monkeypatch):
    v2 = _front_npz(tmp_path)
    dp = 2.5  # beyond the +2.0 D nearest node
    yx = (24, 24)
    depth = _scene_depth(light_dp=dp, light_yx=yx)
    res, out, _w = _drive(tmp_path, monkeypatch, v2, front_focus=True,
                          depth=depth, light_yx=yx)
    lines = out.splitlines()
    ff = [l for l in lines if l.startswith("  front-focus:")]
    assert len(ff) == 1
    assert "beyond_nearest_node=100.000%" in ff[0]
    notes = [l for l in lines if l.startswith("  note:")]
    assert len(notes) == 1
    assert "clamped" in notes[0] and "2.000 D" in notes[0]
    # clamp applied: the truth reproduces the Q3 clamp-to-nearest node — the
    # beyond pixel renders with rows F-1 and F at 0.5/0.5 (NOT an unclamped
    # delta at its true distance, NOT the far rows)
    zt_arr, _f, _b = _leaf_zt(depth)
    img_lin = _img_lin_from_file(tmp_path / "in.png")
    _zt, rows, alpha = _front_weights_and_alpha(
        v2, float(zt_arr[yx[0], yx[1]]))
    assert sorted(int(j) for (j, _wv) in rows) == [11, 12]
    truth, S = _composite_truth(v2, img_lin, yx, [(11, 0.5), (12, 0.5)],
                                alpha)
    err = float(ft.e_metric(res.output_linear, truth)[S].max())
    assert err <= 1e-6, err
    # and the clamped node's α really comes from the back curve at the
    # CLAMPED float32 z_t (nodes agree between the interps exactly)
    raw = np.load(v2)
    odp = np.asarray(raw["object_distances_m"], dtype=np.float64)
    ratb = np.asarray(raw["defocus_ratios"], dtype=np.float64)
    xb = np.abs(1.0 / odp - 1.0 / FOCUS)
    zt_last = np.float32(np.asarray(
        raw["front_object_distances_m"], dtype=np.float64)[-1])
    dpv = max(0.0, float(1.0 / np.float64(zt_last) - 1.0 / FOCUS))
    dmap = float(np.interp(dpv, xb, ratb))
    if dpv > xb[-1]:
        dmap = float(ratb[-1] + (dpv - xb[-1])
                     * (ratb[-1] - ratb[-2]) / (xb[-1] - xb[-2]))
    exp_alpha = float(np.cos(0.5 * np.pi * min(
        dmap / convolve.D_KNEE_LAYERED, 1.0)) ** 2)
    assert abs(alpha - exp_alpha) < 1e-9


def test_mask_decided_in_float64_not_float32_z(tmp_path, monkeypatch):
    """A pixel whose float64 dp is positive but whose float32 z_t collapses
    to exactly z_focus still counts as front (E2 — never ``z_t < z_focus``)."""
    v2 = _front_npz(tmp_path)
    from summicron.depth.diopter import signed_equivalent_depth

    depth = np.full((N, N), ANCHOR, dtype=np.float32)
    z_pix = None
    cand = np.float32(ANCHOR)
    for _ in range(4):
        cand = np.nextafter(cand, np.float32(ANCHOR - 1.0))
        dp_s = 1.0 / float(cand) - 1.0 / ANCHOR
        if dp_s > 0.0 and np.float32(1.0 / (1.0 / FOCUS + dp_s)) \
                == np.float32(FOCUS):
            z_pix = cand
            break
    assert z_pix is not None, "no sub-ulp anchor pixel collapses z_t to focus"
    depth[24, 24] = z_pix
    _zt, front, _b, _s = signed_equivalent_depth(
        depth, ANCHOR, gain=1.0, z_focus=FOCUS, z_far=20.0,
        front_nodes_dp=np.asarray(FRONT_DIOPTERS),
    )
    assert front[24, 24] and int(front.sum()) == 1

    res, out, _w = _drive(tmp_path, monkeypatch, v2, front_focus=True, depth=depth)
    ff = [l for l in out.splitlines() if l.startswith("  front-focus:")]
    assert len(ff) == 1 and "front_px=1" in ff[0]
    assert any(l.startswith("  front-pass:") for l in out.splitlines())
    assert any(l.startswith("  front-composite:")
               for l in out.splitlines())


# ---------------------------------------------------------------------------
# Q5: signed LINEAR mapping through the pipeline
# ---------------------------------------------------------------------------

def test_linear_mapping_is_signed_for_both_sources(tmp_path, monkeypatch):
    """Q5(a): under linear mapping the tap-shift magnitude keeps its sign —
    pixels the shift moves nearer than the focus get FRONT kernels."""
    v2 = _front_npz(tmp_path)
    depth = np.full((N, N), ANCHOR, dtype=np.float32)
    yx = (24, 24)
    depth[yx] = 1.0  # shift = 0.7 - 2.0 = -1.3 -> raw -0.3 -> front
    res, out, _w = _drive(tmp_path, monkeypatch, v2, front_focus=True,
                          depth=depth, mapping="linear", light_yx=yx)
    ff = [l for l in out.splitlines() if l.startswith("  front-focus:")]
    assert len(ff) == 1 and "front_px=1" in ff[0]
    assert any(l.startswith("  front-pass:") for l in out.splitlines())
    # independent Q5 expectation: today's wrapped magnitude, front side
    raw = float(depth[yx]) + (FOCUS - ANCHOR)
    assert raw < FOCUS
    shifted = 2 * FOCUS - raw
    mag = 1.0 / FOCUS - 1.0 / shifted
    zt_formula = 1.0 / (1.0 / FOCUS + mag)
    from summicron.depth.estimate import signed_tap_focus_shift
    z_t, front, _b, anchor = signed_tap_focus_shift(
        depth, (0.5, 0.5), FOCUS,
        front_nodes_dp=np.asarray(FRONT_DIOPTERS, dtype=np.float64),
    )
    assert front[yx] and int(front.sum()) == 1
    assert abs(float(z_t[yx]) - zt_formula) < 1e-6
    img_lin = _img_lin_from_file(tmp_path / "in.png")
    _zt, rows, alpha = _front_weights_and_alpha(v2, float(z_t[yx]))
    truth, S = _composite_truth(v2, img_lin, yx, rows, alpha)
    err = float(ft.e_metric(res.output_linear, truth)[S].max())
    assert err <= 1e-6, err
    # folded OFF differs measurably on the ring (no sign under the old
    # |dp| fold — the wrapped side selects BACK kernels there)
    res_off, out_off, _ = _drive(tmp_path, monkeypatch, v2, front_focus=False,
                                 depth=depth, mapping="linear", light_yx=yx)
    assert "front-focus" not in out_off
    yy, xx = np.mgrid[:N, :N]
    cheb = np.maximum(np.abs(yy - yx[0]), np.abs(xx - yx[1]))
    ring = S & (cheb == 1)
    d = float(np.max(np.abs(res_off.output_linear[ring]
                           - res.output_linear[ring])))
    assert d > 0.02 * float(np.max(img_lin[yx]))


# ---------------------------------------------------------------------------
# E7: the second memory guard names the front pass
# ---------------------------------------------------------------------------

def test_second_memory_guard_names_front_pass(tmp_path, monkeypatch):
    """Budget between back-only and with-front peaks: the front scene raises
    a MemoryBudgetError naming the front pass; the front-free scene passes."""
    big = 384  # pix_scale separates back K (13) from front K (15)
    v2 = write_synthetic_tensor_v2(tmp_path / "v2b.npz")
    from summicron.render.convolve import _estimate_peak_breakdown

    pix_scale = big / CORPUS_REF
    back_k = max(3, int(round(H_BACK * pix_scale)) | 1)
    front_k = max(3, int(round(H_FRONT * pix_scale)) | 1)
    assert front_k > back_k
    base = _estimate_peak_breakdown(big, big, 11, kernel_size=back_k, n_radial=12)
    with_front = _estimate_peak_breakdown(
        big, big, 11, kernel_size=back_k, n_radial=12,
        front_slabs=len(FRONT_DIOPTERS) + 1, front_kernel_size=front_k,
    )
    assert "front" not in base and base["total"] < with_front["total"]
    budget = int((base["total"] + with_front["total"]) // 2)
    monkeypatch.setenv("ISUMMICRON_MAX_BYTES", str(budget))

    # front scene -> the SECOND guard fires and names the front pass
    yx = (24, 24)
    depth = _scene_depth(light_dp=0.3, light_yx=yx, n=big)
    # Match by class name: other tests reload summicron.render.convolve, so
    # the class object imported at module top may not be the one raised.
    with pytest.raises(RuntimeError) as ei:
        _drive(tmp_path, monkeypatch, v2, front_focus=True, depth=depth,
               light_yx=yx, n=big)
    assert type(ei.value).__name__ == "MemoryBudgetError"
    assert "front pass" in str(ei.value)

    # front-free scene at the same budget -> no new raise (E7)
    res, out, _w = _drive(
        tmp_path, monkeypatch, v2, front_focus=True,
        depth=np.full((big, big), ANCHOR, dtype=np.float32), n=big,
    )
    assert res.output_u8.shape == (big, big, 3)
    assert "front-focus" not in out
