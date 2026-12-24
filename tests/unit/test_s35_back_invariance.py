"""s35 A5/B3 (fast + slow): back-pixel invariance, scoped per path (Skeptic 4).

The reference for every case is the v1 tensor + switch OFF, rendered in the
SAME process (a unit test cannot reach the base tree). Property checked on
the LINEAR output with ``shadow_match_mode`` off; u8 and the frame-global
stats lines are not compared (Skeptic 4 scope).

Re-derived for B3 (locked-spec-s35-composite.md §2.5/§2.7): the front pass
is now the OVER composite, so the untouched region is the OUTSIDE of the
support S = dilate(front, max(pf,pb)+1) — the spill band inside S is the
new computed territory (verified against the independent float64 truth in
test_s35_front_composite, reported only here).

* OFF path: every pixel OUTSIDE S (and outside the front mask) is
  byte-identical provided the active back-slab set is unchanged; when a
  slab drops below ``_EMPTY_SKIP_THRESH`` because front pixels left it, the
  test reports counts and gates the pixels with zero weight on that slab.
* ON path (``--occlusion-compositing on``): every pixel farther than the
  B3 band max(pf, pb) + 1 px (OB-8, was back pad + 1) from any front pixel
  satisfies |d| <= 1e-6 * max(ref, 1) on the linear output (user ruling,
  RULINGS.md 2026-11-18); the count and max abs of nonzero diffs there are
  printed. Pixels inside the band are reported, not gated.

Scenes: the kitchen (tap 0.40 0.39), the bench (0.40 0.45) and an internal
FG-type fixture (front plane + subject), both lenses. Real HEICs / built
tensors absent -> skip with a printed reason.
"""
from __future__ import annotations

import contextlib
import io
import json
import warnings
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from summicron.render.api import RenderOptions, render_image

ROOT = Path(__file__).resolve().parents[2]
KITCHEN = ROOT / "iphoneImage" / "Demo_input.HEIC"
BENCH = ROOT / "iphoneImage" / "IMG_6915.HEIC"
TENSOR_DIR_V1 = ROOT / "runs" / "s35_front" / "tensors" / "v1"
TENSOR_DIR_V2 = ROOT / "runs" / "s35_front" / "tensors" / "v2"
MANIFEST = ROOT / (
    "doc/plan/phase2/section35_front-focus-053/tensors-v2-manifest.json"
)

DOWNRES = 512


def _tensor(lens: str, kind: str) -> Path:
    d = TENSOR_DIR_V1 if kind == "v1" else TENSOR_DIR_V2
    if kind == "v1":
        p = d / f"psf_lens{lens}_{'us3006249_fu0.4' if lens == '35' else 'doublegauss_fu0.4'}.npz"
    else:
        if not d.is_dir() or not MANIFEST.is_file():
            pytest.skip(f"v2 tensors absent ({d}); run the A3 builds")
        p = d / json.loads(MANIFEST.read_text())["lenses"][lens]["file"]
    if not p.is_file():
        pytest.skip(f"{kind} tensor missing: {p}")
    return p


def _fg_scene(n=320):
    """Internal FG-type synthetic scene: subject block + near plane rect in
    FRONT of the anchor (both sides present). (image uint8, depth metres)."""
    rng = np.random.default_rng(7)
    u8 = np.full((n, n, 3), 40, dtype=np.uint8)
    u8 += rng.integers(0, 40, (n, n, 3), dtype=np.uint8)
    u8[int(0.30 * n):int(0.80 * n), int(0.38 * n):int(0.62 * n)] = 120
    depth = np.full((n, n), 2.0, dtype=np.float32)  # anchor at the tap
    depth[int(0.30 * n):int(0.80 * n), int(0.38 * n):int(0.62 * n)] = 2.0
    depth[:int(0.30 * n), :int(0.38 * n)] = 1.05  # front plane (~0.41 D)
    depth[:int(0.15 * n), :int(0.20 * n)] = 0.9   # deeper front (~0.59 D)
    return u8, depth


def _render(tmp_path, monkeypatch, img_or_path, tensor_p, *, focus_xy,
            front_focus, occlusion, patch_depth=None):
    from summicron.depth import estimate as est

    if isinstance(img_or_path, np.ndarray):
        img_path = tmp_path / "fg.png"
        Image.fromarray(img_or_path, "RGB").save(img_path)
    else:
        img_path = img_or_path
    if patch_depth is not None:
        monkeypatch.setattr(
            est, "extract_lidar_depth",
            lambda p, target_hw=None, **kw: patch_depth.copy(),
        )
    opts = RenderOptions(
        image_path=img_path, tensor_path=Path(tensor_p),
        focus_xy=focus_xy, depth_source="lidar", depth_guided="off",
        depth_mapping="diopter", depth_gain=1.0, hdr_source="none",
        tonemap="ci", downres=DOWNRES if patch_depth is None else None,
        occlusion_compositing=occlusion, front_focus=front_focus,
        edge_layers="off",      # s42: the oracle is the front pass, which the layers replace
        back_halo="off", wedge_blend="legacy",   # the goldens predate back_halo (0.5.5) and blended angles
        save=False, return_linear=True, out_dir=tmp_path / "o",
    )
    buf = io.StringIO()
    with warnings.catch_warnings(record=True) as rec:
        warnings.simplefilter("always")
        with contextlib.redirect_stdout(buf):
            res = render_image(opts)
    return res, buf.getvalue(), [str(m) for m in rec]


def _front_masks(tensor_p, depth, focus_xy):
    """(z_t, front, beyond) from the A4 float64-signed leaf function (E2),
    with the SAME anchor the pipeline uses (3x3 tap median)."""
    from summicron.depth.diopter import signed_equivalent_depth
    from summicron.depth.estimate import apply_tap_focus_shift
    from summicron.render.convolve import load_tensor

    t = load_tensor(tensor_p)
    nodes = np.asarray(t["front"]["signed_diopters"], dtype=np.float64)
    od = np.asarray(t["object_distances_m"], dtype=np.float64)
    _shifted, anchor = apply_tap_focus_shift(depth, focus_xy, 0.7)
    z_t, front, beyond, _stats = signed_equivalent_depth(
        depth, anchor, gain=1.0, z_focus=0.7,
        z_far=float(od[-1]), front_nodes_dp=nodes,
    )
    return z_t, front, beyond, anchor


def _scaled_pads(t, H, W):
    """(pf, pb): the engine's own scaled pads at this resolution — back box
    from ``kernels``, FRONT box from the v2 front block (§0 fact 6 rule
    Hf >= 183 gives pf >= pb, but the max is taken as in the product)."""
    ps = max(H, W) / int(t["corpus_ref_long_edge"])
    box_b = int(np.asarray(t["kernels"]).shape[-1])
    box_f = int(t["front"]["box"])
    kb = max(3, int(round(box_b * ps)) | 1) if ps < 0.95 else box_b
    kf = max(3, int(round(box_f * ps)) | 1) if ps < 0.95 else box_f
    return kf // 2, kb // 2


def _assert_invariant(ref_lin, got_lin, front, *, mode, pf, pb):
    """ON-path band gate: B3 widened the band to max(pf, pb) + 1 (OB-8);
    pixels FARTHER than that from any front pixel agree to rtol 1e-6
    (ruling 2026-11-18); inside the band is reported, not gated.
    (The OFF-path gate lives in :func:`_assert_invariant_off` — it must
    account for renderer slabs dropped below ``_EMPTY_SKIP_THRESH``.)"""
    from scipy.ndimage import binary_dilation

    assert mode == "on", "OFF path must use _assert_invariant_off (Q13 iv)"
    # square window: the composite footprint is max(pf, pb) + 1 (S, §2.5)
    band = binary_dilation(
        front, structure=np.ones((3, 3), dtype=bool),
        iterations=max(int(pf), int(pb)) + 1
    )
    keep = ~band
    n_band = int(band.sum()) - int(front.sum())
    print(f"band (not gated): {n_band} px within max(pf, pb) + 1 of front")
    g = got_lin[keep].astype(np.float64)
    r = ref_lin[keep].astype(np.float64)
    d = np.abs(g - r)
    nz = d > 0
    print(f"ON far-field: {int(nz.sum())} nonzero diffs, "
          f"max abs diff {float(d.max()) if d.size else 0.0:.3e}")
    bad = d > 1e-6 * np.maximum(r, 1.0)
    assert not bad.any(), (
        f"{int(bad.any(axis=-1).sum())} px exceed rtol 1e-6 outside the "
        "scatter band (ON path, RULINGS 2026-11-18)"
    )


def _assert_invariant_off(ref_lin, got_lin, front, depth, anchor, od,
                          pf, pb):
    """OFF path per spec (Skeptic 4 / Q13 iv), re-derived for B3: pixels
    OUTSIDE the composite support S = dilate(front, max(pf,pb)+1) are byte-
    identical (§2.5 copy rule) PROVIDED the active back-slab set is
    unchanged; when forcing front pixels to the focus row drops a slab
    below ``_EMPTY_SKIP_THRESH``, report counts and gate only the pixels
    with zero weight on every dropped slab (same rule as the FG-fixture
    branch, one implementation). Pixels inside S but off the front mask are
    the NEW computed spill — reported, compared against the independent
    truth in test_s35_front_composite, never gated against the v1 ref here.
    """
    from summicron.depth.diopter import diopter_equivalent_depth
    from summicron.render.convolve import _EMPTY_SKIP_THRESH, compute_slab_weights

    # BOTH sets describe the RENDERER's slabs: gather weights come from the
    # MAPPED depth (convolve.py:2535 consumes the pipeline's diopter-mapped
    # depth_m), never the raw metric depth. OFF = folded mapping (what the
    # pipeline hands render() with the switch off); ON = the same mapping
    # with front pixels forced to the focus node (the signed leaf keeps
    # back pixels tobytes-equal to the folded mapping, E4).
    mapped = diopter_equivalent_depth(depth, anchor, gain=1.0, z_focus=0.7,
                                      z_far=float(od[-1]))
    back_view = np.where(front, np.float32(0.7), mapped)
    w_off = compute_slab_weights(mapped, od)
    w_on = compute_slab_weights(back_view, od)
    a_off = {d for d in range(w_off.shape[0])
             if float(w_off[d].max()) >= _EMPTY_SKIP_THRESH}
    a_on = {d for d in range(w_on.shape[0])
            if float(w_on[d].max()) >= _EMPTY_SKIP_THRESH}
    dropped = sorted(a_off - a_on)
    print(f"active back slabs OFF={sorted(a_off)} ON={sorted(a_on)} "
          f"dropped={dropped}")
    from scipy.ndimage import binary_dilation
    S = binary_dilation(front, structure=np.ones((3, 3), dtype=bool),
                        iterations=max(int(pf), int(pb)) + 1)
    keep = ~front & ~S
    for d in dropped:
        keep &= (w_off[d] == 0)
    n_reported = int(((~keep) & (~front)).sum())
    print(f"reported (weight on dropped slab): {n_reported} px")
    assert got_lin[keep].tobytes() == ref_lin[keep].tobytes(), (
        f"{int(np.count_nonzero(got_lin[keep] != ref_lin[keep]))}"
        " values changed outside the dropped-slab exemption (OFF path)"
    )


# ---------------------------------------------------------------------------
# fast half: the scope helpers' rules on synthetic arrays (no assets)
# ---------------------------------------------------------------------------

_FAST_OD = np.linspace(0.7, 20.0, 11)


def _fast_front(n=64):
    front = np.zeros((n, n), dtype=bool)
    front[24:40, 24:40] = True
    return front


def test_scaled_pads_fast():
    """§0 fact 6 / OB-8: the helper reproduces the engine's scaled pads —
    exact boxes at pix_scale 1, odd-rounded scaling below 0.95 (front box
    from the v2 front block, back box from ``kernels``)."""
    t = {"kernels": np.zeros((1, 1, 183, 183)),
         "corpus_ref_long_edge": 2048,
         "front": {"box": 203}}
    pf1, pb1 = _scaled_pads(t, 2048, 2048)
    assert (pf1, pb1) == (101, 91)          # unscaled: box // 2
    pfh, pbh = _scaled_pads(t, 1024, 1024)  # pix_scale 0.5 -> odd-rounded
    assert (pfh, pbh) == (51, 46)           # round(203/2)|1=103, round(183/2)|1=93
    assert pf1 >= pb1 and pfh >= pbh


def test_assert_invariant_on_band_rule():
    """ON gate (OB-8): diffs inside the band max(pf, pb) + 1 are reported,
    not gated; any pixel BEYOND the band exceeding rtol 1e-6 must RAISE."""
    front = _fast_front()
    ref = np.zeros((64, 64, 3), dtype=np.float32)
    got = ref.copy()
    got[30:34, 30:34] = 0.25                # inside the band (front itself)
    got[45, 30] = 0.25                      # inside the band, off the mask
    _assert_invariant(ref, got, front, mode="on", pf=8, pb=5)
    got_far = ref.copy()
    got_far[60, 60] = 0.25                  # rows 15..48 only inside band
    with pytest.raises(AssertionError):
        _assert_invariant(ref, got_far, front, mode="on", pf=8, pb=5)


def test_assert_invariant_off_copy_rule():
    """OFF gate (§2.5 copy rule): the byte compare runs on ~front & ~S; the
    spill band inside S and the front pixels themselves are exempt, a change
    beyond S must RAISE (depth flat at a back node -> no dropped slab)."""
    front = _fast_front()
    ref = np.full((64, 64, 3), 0.5, dtype=np.float32)
    depth = np.full((64, 64), float(_FAST_OD[2]), dtype=np.float32)
    got = ref.copy()
    got[45, 30] = 0.25                      # inside S (9-px reach), back px
    got[30, 30] = 0.75                      # a front pixel (exempt)
    _assert_invariant_off(ref, got, front, depth, 0.7, _FAST_OD, 8, 5)
    got_far = ref.copy()
    got_far[60, 60] = 0.25                  # beyond S -> must raise
    with pytest.raises(AssertionError):
        _assert_invariant_off(ref, got_far, front, depth, 0.7, _FAST_OD, 8, 5)


# ---------------------------------------------------------------------------
# real HEIC scenes (kitchen / bench), both lenses
# ---------------------------------------------------------------------------

_REAL = [
    ("kitchen", KITCHEN, (0.40, 0.39)),
    ("bench", BENCH, (0.40, 0.45)),
]


@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
@pytest.mark.parametrize("scene", _REAL, ids=["kitchen", "bench"])
@pytest.mark.parametrize("occlusion", ["off", "on"])
def test_real_scene_back_invariance(tmp_path, monkeypatch, lens, scene,
                                    occlusion):
    name, path, focus = scene
    if not path.is_file():
        pytest.skip(f"real scene absent: {path}")
    v1 = _tensor(lens, "v1")
    v2 = _tensor(lens, "v2")
    ref, _so, _w = _render(tmp_path, monkeypatch, path, v1,
                           focus_xy=focus, front_focus=False,
                           occlusion=occlusion)
    got, so, _w = _render(tmp_path, monkeypatch, path, v2,
                          focus_xy=focus, front_focus=True,
                          occlusion=occlusion)
    # the composite pads of the reference engine at this downres (§2.5/§2.8)
    from summicron.render.convolve import load_tensor
    t = load_tensor(v2)
    H, W = ref.output_linear.shape[:2]
    pf, pb = _scaled_pads(t, H, W)
    # front mask at render resolution: reproduce the pipeline's mapped depth
    depth = _extract_at(path, (H, W))
    z_t, front, beyond, anchor = _front_masks(v2, depth, focus)
    od = np.asarray(t["object_distances_m"], dtype=np.float64)
    if occlusion == "off":
        _assert_invariant_off(ref.output_linear, got.output_linear, front,
                              depth, anchor, od, pf, pb)
    else:
        _assert_invariant(ref.output_linear, got.output_linear, front,
                          mode="on", pf=pf, pb=pb)
    if not front.any():
        assert "front-focus" not in so
        assert "front-composite" not in so
    else:
        assert "front-pass:" in so
        assert "front-composite:" in so


def _extract_at(path, hw):
    from summicron.depth.estimate import extract_lidar_depth
    return extract_lidar_depth(path, target_hw=hw)


# ---------------------------------------------------------------------------
# internal FG-type fixture (front plane present), both lenses
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
@pytest.mark.parametrize("occlusion", ["off", "on"])
def test_fg_fixture_back_invariance(tmp_path, monkeypatch, lens, occlusion):
    v1 = _tensor(lens, "v1")
    v2 = _tensor(lens, "v2")
    u8, depth = _fg_scene()
    ref, _so, _w = _render(tmp_path, monkeypatch, u8, v1, focus_xy=(0.5, 0.5),
                           front_focus=False, occlusion=occlusion,
                           patch_depth=depth)
    got, so, _w = _render(tmp_path, monkeypatch, u8, v2, focus_xy=(0.5, 0.5),
                          front_focus=True, occlusion=occlusion,
                          patch_depth=depth)
    assert "front-pass:" in so  # the fixture really has front pixels
    assert "front-composite:" in so  # B3: the new line too (§2.7)
    z_t, front, beyond, anchor = _front_masks(v2, depth, (0.5, 0.5))
    assert front.any()
    from summicron.render.convolve import load_tensor
    t = load_tensor(v2)
    od = np.asarray(t["object_distances_m"], dtype=np.float64)
    H, W = front.shape
    pf, pb = _scaled_pads(t, H, W)
    if occlusion == "off":
        # same dropped-slab report-and-gate rule as the real scenes (Q13 iv),
        # widened outside the B3 composite support S (§2.5 copy rule)
        _assert_invariant_off(ref.output_linear, got.output_linear, front,
                              depth, anchor, od, pf, pb)
    else:
        _assert_invariant(ref.output_linear, got.output_linear, front,
                          mode="on", pf=pf, pb=pb)
