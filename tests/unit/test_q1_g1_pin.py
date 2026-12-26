"""Slow pin for the focus-fidelity metrics (one canonical render).

Measured 2026-11-09 on the bench photo @ (0.40, 0.45), canonical bench, 2048:
    ger_band=0.95272  ssim_band=0.99030  ovfrac=0.0
    ger_rgb=(0.96266, 0.94796, 0.92835)  coverage=0.45398  n_px=33587
Re-baselined for 0.5.0 (ray-traced 35 mm default tensor, approved default look;
measured on the committed artifact, tolerance 1e-4):
    ger_band=0.99842  ssim_band=0.99824  ovfrac=0.0
    ger_rgb=(0.99872, 0.99832, 0.99831)  coverage=0.03221  n_px=2383

Re-baselined for 0.6.1 (LiDAR disparity is resized before it is
turned into metres. All movement is from that change: the arm fix and edge_lights
move none of these values. edge_lights="off" does not reproduce 0.6.0):
    ger_band=0.91083  ssim_band=0.99920  ovfrac=0.00040
    ger_rgb=(0.93442, 0.90204, 0.86280)  coverage=0.27064  n_px=20023
0.6.0 (edge layers and 64 blended blur angles are
the default; edge_layers="off" with wedge_blend="legacy" reproduces the 0.5.5 values):
    ger_band=0.91064  ssim_band=0.99917  ovfrac=0.00020
    ger_rgb=(0.93435, 0.90177, 0.86277)  coverage=0.27046  n_px=20010
0.5.5 (RenderOptions.back_halo default flipped
"off" -> "auto", so this render and its md5 pin moved;
back_halo="off" reproduces the 0.5.4 values below. Tolerance 1e-4):
    ger_band=0.92151  ssim_band=0.99954  ovfrac=0.0
    ger_rgb=(0.94504, 0.91258, 0.87202)  coverage=0.27046  n_px=20010
History (older pins and tensors):
Re-baselined for 0.5.4 (default front focus on since 0.5.3,
tent back blend + odd zoomed box; measured 4x in fresh processes, identical
to the last digit, tolerance 1e-4):
    ger_band=0.90898  ssim_band=0.99953  ovfrac=0.0
    ger_rgb=(0.93333, 0.89981, 0.86007)  coverage=0.27046  n_px=20010
Re-baselined 2026-11-09 when the exact d0 delta became the default (the old
values above are the pre-flip numbers; coverage / n_px unchanged):
    ger_band=0.98002  ssim_band=0.99796  ovfrac=0.0
    ger_rgb=(0.99872, 0.99832, 0.99831)  coverage=0.45398  n_px=33587
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pytest

from summicron.render._bench import G1_FOCUS_XY, G1_IMAGE, G1_MD5

ROOT = Path(__file__).resolve().parents[2]
IMAGE = ROOT / G1_IMAGE

pytestmark = pytest.mark.slow


def test_q1_metrics_pinned_on_g1(tmp_path):
    pytest.importorskip("skimage")
    if sys_platform_not_darwin() or not IMAGE.exists():
        pytest.skip("needs macOS + canonical HEIC")
    from summicron.render.api import RenderOptions, render_image

    out = tmp_path / "g1.jpg"
    opts = RenderOptions.canonical_bench(
        IMAGE, G1_FOCUS_XY, out_path=out, return_linear=True
    )
    sink: dict = {}
    res = render_image(opts, _eval_sink=sink, on_progress=lambda m: None)

    assert hashlib.md5(out.read_bytes()).hexdigest() == G1_MD5
    # Identity-snap guard: with the front pass on (0.5.3 default) the front
    # composite recomputes the support band around front pixels, so alpha==1
    # pixels there drift by float32 rounding (2.4e-7 measured, u8 md5 pinned
    # above). The exact-identity property of the back pass is therefore
    # checked on the same bench with front_focus=False (measured 0.0).
    opts_nf = RenderOptions.canonical_bench(
        IMAGE, G1_FOCUS_XY, out_path=tmp_path / "g1_nofront.jpg",
        return_linear=True, front_focus=False,
    )
    sink_nf: dict = {}
    res_nf = render_image(opts_nf, _eval_sink=sink_nf, on_progress=lambda m: None)
    a1 = sink_nf["alpha"] == 1.0
    assert a1.any()
    diff = np.abs(res_nf.output_linear - sink_nf["ref_lin"]).max(axis=2)
    assert float(diff[a1].max()) == 0.0

    ff = res.diagnostics.focus_fidelity
    assert ff is not None
    assert res.diagnostics.center_ssim == ff["ssim_band"]
    tol = 1e-4
    assert ff["ger_band"] == pytest.approx(0.91083, abs=tol)
    assert ff["ssim_band"] == pytest.approx(0.99920, abs=tol)
    assert ff["ovfrac"] == pytest.approx(0.00040, abs=tol)
    for got, want in zip(ff["ger_rgb"], (0.93442, 0.90204, 0.86280)):
        assert got == pytest.approx(want, abs=tol)
    assert ff["coverage"] == pytest.approx(0.27064, abs=tol)
    assert ff["n_px"] == 20023


def sys_platform_not_darwin() -> bool:
    import sys
    return sys.platform != "darwin"
