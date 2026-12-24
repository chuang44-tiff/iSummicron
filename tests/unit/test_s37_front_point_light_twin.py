"""R19.2: tent + odd twin of
``test_s35_front_pass.py::test_front_point_light_equals_direct_front_convolution``.

A rendered front point light equals the direct front convolution under the
SHIPPED RenderOptions defaults (``back_blend="tent"``, ``box_parity="odd"``;
neither is passed). The float64 oracle is tent- and parity-aware and uses the
same tolerance as the legacy test (rtol 1e-6 at the light, e <= 1e-6 on S,
rtol 1e-6 outside S):

* tent: the front partition is linear hats in diopters (one-hot at a node)
  and the front identity-snap alpha is ``cos^2(pi/2 * min(dp / knee, 1))``
  in diopters (knee 0.10 D on a tensor with no stored back_diopters), not the
  legacy back-curve ratio over ``D_KNEE_LAYERED``.
* odd: the delta predicate in the oracle is "strict centred delta" (odd: only
  the shared focus row is a delta unit; the legacy content predicate
  ``peak > 0.5 * sum`` would also treat the near-delta K = 3 front kernels as
  deltas and misses at 0.05 D by 8e-4, which the test asserts as a control).
  The zoom is the odd-box zoom (independent float64 affine resample for an
  even zoomed side, the legacy zoom for an odd one). At this 96 px frame the
  zoomed sides are 3 (203 -> 3.4, 183 -> 3.1), so the zoom is the odd-side
  case; an even-side frame (56 px) is NOT covered here (see the REPIN report).
"""
from __future__ import annotations

import contextlib
import io
import warnings
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from scipy.ndimage import affine_transform

from summicron.render import convolve
from summicron.render.api import RenderOptions, render_image
from tests.fixtures import front_truth as ft
from tests.unit import test_s35_front_pass as lp
from tests.unit.test_s35_front_pass import (
    ANCHOR, CORPUS_REF, FOCUS, FRONT_DIOPTERS, H_BACK, H_FRONT,
)

N = 96
KNEE_TENT = 0.10


def _odd_scaled_kernel(k2d, K, pix_scale, box):
    """Independent float64 odd-box zoom: even Z = round(box * ps) -> K = Z + 1
    by one affine resample (cubic, constant 0), clip at 0, L1 renorm; odd Z
    keeps the legacy zoom (delegated); Z = 0 is the centred delta."""
    kb = np.asarray(k2d, dtype=np.float64)
    if pix_scale >= 0.95:
        return kb.astype(np.float32)
    nz = np.argwhere(kb != 0)
    if len(nz) == 1 and tuple(nz[0]) == (box // 2, box // 2) and kb[box // 2, box // 2] > 0:
        d = np.zeros((K, K), np.float32)
        d[K // 2, K // 2] = 1.0
        return d
    Z = int(round(box * pix_scale))
    if Z == 0:
        d = np.zeros((K, K), np.float32)
        d[K // 2, K // 2] = 1.0
        return d
    if Z % 2:
        return _LEGACY_SCALED(k2d, K, pix_scale, box)
    Ks = Z + 1
    assert Ks == K
    s = (Z - 1) / (box - 1)
    out = affine_transform(kb, [1.0 / s, 1.0 / s],
                           offset=(box - 1) / 2.0 - ((Ks - 1) / 2.0) / s,
                           output_shape=(Ks, Ks), order=3, mode="constant", cval=0.0)
    out = np.maximum(out, 0.0)
    tot = out.sum()
    if tot > 1e-10:
        out = out / tot
    else:
        out = np.zeros((Ks, Ks))
        out[Ks // 2, Ks // 2] = kb.sum()
    return out.astype(np.float32)


_LEGACY_SCALED = ft.scaled_kernel
_LEGACY_IS_DELTA = ft.is_delta


def _odd_is_delta(k):
    """Odd: only a strict single-pixel centred delta (the shared focus row)."""
    k = np.asarray(k)
    nz = np.argwhere(k != 0)
    return bool(len(nz) == 1 and tuple(nz[0]) == (k.shape[0] // 2, k.shape[1] // 2)
                and k[k.shape[0] // 2, k.shape[1] // 2] > 0)


def _drive_shipped(tmp_path, monkeypatch, tensor_path, *, front_focus, depth, light_yx):
    from summicron.depth import estimate as est

    lp._write_img(tmp_path, light_yx=light_yx, n=N)
    monkeypatch.setattr(est, "extract_lidar_depth",
                        lambda p, target_hw=None, **kw: depth.copy())
    opts = RenderOptions(
        image_path=tmp_path / "in.png", tensor_path=Path(tensor_path),
        focus_xy=(0.5, 0.5), depth_source="lidar", depth_guided="off",
        depth_mapping="diopter", depth_gain=1.0, hdr_source="none", tonemap="ci",
        front_focus=front_focus, save=False, return_linear=True,
        out_dir=tmp_path / "out",
        # s44: the oracle turns kernels in 8 hard wedges (the blended default
        # is checked against the turned kernel in test_s44_wedge_blend.py)
        wedge_blend="legacy",
    )
    # the point of the twin: nothing about blend or box is passed
    assert opts.back_blend == "tent" and opts.box_parity == "odd"
    buf = io.StringIO()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with contextlib.redirect_stdout(buf):
            res = render_image(opts)
    return res, buf.getvalue()


def _tent_rows(v2, zt_val):
    """Independent float64 front partition under tent: linear hats in
    diopters in front of the focus over the node list [focus, f1..fF]
    (n_j = 1/od_j - 1/od_0), unlike the legacy smoothstep partition of
    ``lp._front_weights_and_alpha`` (which gives 0.5 / 0.5 at a node)."""
    raw = np.load(v2)
    od = np.concatenate(([FOCUS], np.asarray(raw["front_object_distances_m"],
                                             dtype=np.float64)))
    n = 1.0 / od - 1.0 / od[0]
    x = float(np.clip(1.0 / float(np.float64(np.float32(zt_val))) - 1.0 / od[0],
                      0.0, n[-1]))
    rows = []
    for j in range(len(n)):
        rise = 1.0 if j == 0 else (x - n[j - 1]) / (n[j] - n[j - 1])
        fall = 1.0 if j == len(n) - 1 else (n[j + 1] - x) / (n[j + 1] - n[j])
        w = min(max(min(rise, fall), 0.0), 1.0)
        if w > 0.0:
            rows.append((j, w))
    assert abs(sum(w for _j, w in rows) - 1.0) < 1e-12
    return rows


def _tent_alpha(zt_val):
    dp = max(0.0, 1.0 / float(np.float64(np.float32(zt_val))) - 1.0 / FOCUS)
    return float(np.cos(0.5 * np.pi * min(dp / KNEE_TENT, 1.0)) ** 2)


@pytest.mark.parametrize("light_dp", [0.1, 0.05])
def test_front_point_light_equals_direct_front_convolution_tent_odd(
        tmp_path, monkeypatch, light_dp):
    ps = N / CORPUS_REF
    assert round(H_FRONT * ps) % 2 == 1 and round(H_BACK * ps) % 2 == 1

    v2 = lp._front_npz(tmp_path)
    yx = (24, 24)
    depth = lp._scene_depth(light_dp=light_dp, light_yx=yx, n=N)
    res, out = _drive_shipped(tmp_path, monkeypatch, v2, front_focus=True,
                              depth=depth, light_yx=yx)
    lin_on = res.output_linear
    img_lin = lp._img_lin_from_file(tmp_path / "in.png")
    zt_arr, _f, _b = lp._leaf_zt(depth)
    zt_front = float(zt_arr[yx[0], yx[1]])
    _zt, rows_legacy, _alpha_legacy = lp._front_weights_and_alpha(v2, zt_front)
    rows = _tent_rows(v2, zt_front)
    alpha = _tent_alpha(zt_front)
    if light_dp == 0.05:
        # the discriminator: tent and legacy alpha differ at an off-knee node
        assert abs(alpha - _alpha_legacy) > 1e-3, (alpha, _alpha_legacy)
    if light_dp == 0.1:
        # at a node the tent partition is one-hot, the smoothstep one is 0.5/0.5
        assert sorted(j for j, _w in rows_legacy) == [0, 1]
        assert rows[-1][0] == 1 and rows[-1][1] > 1.0 - 1e-6

    # the parity-aware oracle: odd zoom and odd delta predicate in the truth
    monkeypatch.setattr(ft, "scaled_kernel", _odd_scaled_kernel)
    monkeypatch.setattr(ft, "is_delta", _odd_is_delta)
    truth, S = lp._composite_truth(v2, img_lin, yx, rows, alpha)
    if light_dp == 0.05:
        # control: the legacy content delta-predicate does not match the shipped render
        monkeypatch.setattr(ft, "is_delta", _LEGACY_IS_DELTA)
        truth_c, S_c = lp._composite_truth(v2, img_lin, yx, rows, alpha)
        assert float(ft.e_metric(lin_on, truth_c)[S_c].max()) > 1e-4
        monkeypatch.setattr(ft, "is_delta", _odd_is_delta)

    got = lin_on[yx[0], yx[1]]
    assert np.allclose(got, truth[yx[0], yx[1]], rtol=1e-6, atol=0.0), got
    err = float(ft.e_metric(lin_on, truth)[S].max())
    print(f"twin tent+odd dp={light_dp}: max e on S = {err:.3g} (tolerance 1e-6)")
    assert err <= 1e-6, err
    mask_out = ~S
    assert np.allclose(lin_on[mask_out], img_lin[mask_out], rtol=1e-6, atol=0.0)
    assert "  front-pass: active_front_slabs=" in out
