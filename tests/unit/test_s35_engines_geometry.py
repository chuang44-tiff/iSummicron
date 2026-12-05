"""s35 Tier C (C2): G-C5 tiled half — front geometry of the tiled engine
(locked-spec-s35-engines.md §4 G-C5).

The front pass has its OWN geometry: front K, pf, its own N from
``tile_n_for_ksize`` and its own tile plan (§2.3, fact 6). An engine that
reused the back pad / back tile plan fails here:

* a front matte impulse placed beyond a tile edge at a distance STRICTLY
  between ``pb`` and ``pf`` (12 px at this geometry: pb 7, pf 15), with the
  spill beyond the tile edge present (non-zero where the reference is
  non-zero);
* a front plane ENDING 1 px outside a tile, and a light 1 px outside a tile;
* a front light near EACH frame corner at radial_frac >= 0.9;
* tiled vs reference within the tiled ceilings (tests/fixtures/tolerance.py,
  TIERS["B"], never loosened), full frame and field-edge annulus.

Plus the N table (both front K classes, incl. the mixed-N condition front
K > 99 -> N 512 with back K <= 99 -> N 324) and the §2.3 front-geometry
refusals with their exact text through ``convolve.run_cli_render`` (one
``render:`` line, exit 2).
"""
from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest

from summicron.render import convolve
from summicron.render import _tile_schedule as ts
from tests.fixtures import front_engine_scenes as fes
from tests.fixtures import tolerance

N_FR = 96


@pytest.fixture(autouse=True)
def _live_modules():
    import importlib
    g = globals()
    g["convolve"] = importlib.import_module("summicron.render.convolve")
    yield


def _render_pair(scene, **kw):
    outs = {}
    for engine in ("reference", "tiled"):
        tensor, u8, depth, mask = scene
        img = u8.astype(np.float32) / 255.0
        lines, stats = [], {}
        with contextlib.redirect_stdout(io.StringIO()):
            u8o, lin = convolve.render(
                img, tensor, depth_m=depth.astype(np.float32),
                front_focus=True, front_mask=mask, engine=engine,
                on_progress=lines.append, stats=stats, **kw)
        outs[engine] = {"lin": lin, "u8": u8o, "lines": lines, "stats": stats}
    return outs


_CACHE = {}


def _halo_pair():
    if "halo" not in _CACHE:
        _CACHE["halo"] = _render_pair(fes.tile_halo_scene())
    return _CACHE["halo"]


# ---------------------------------------------------------------------------
# G-C5: tile-edge geometry within the ceilings
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_tile_edge_scene_within_ceilings():
    res = tolerance.evaluate(_halo_pair()["reference"]["lin"],
                             _halo_pair()["tiled"]["lin"], tier="B",
                             ref8=_halo_pair()["reference"]["u8"],
                             test8=_halo_pair()["tiled"]["u8"])
    assert res["ok"], tolerance.summary(res)
    # the front-pass line ran on both engines
    for eng in ("reference", "tiled"):
        assert any(ln.startswith("  front-pass:")
                   for ln in _halo_pair()[eng]["lines"]), eng


def _band_energy(pair, band):
    """(ref, tiled) PER-PIXEL |values| on a band (3-D slice, channels kept).
    The gates use BOTH criteria: the per-pixel non-zero agreement required
    by G-C5 ("non-zero where the reference is non-zero" — a band-L1 ratio
    alone can hide a zeroed 1-px tail) and the aggregate L1 ratio."""
    return (np.abs(pair["reference"]["lin"][band]),
            np.abs(pair["tiled"]["lin"][band]))


def _assert_band(pair, band):
    ref, tiled = _band_energy(pair, band)
    nz = ref != 0.0
    assert nz.any(), f"reference band {band} is all zero"
    assert (tiled[nz] != 0.0).all(), (
        f"tiled zeroed {int((~(tiled[nz] != 0.0)).sum())} pixel(s) the "
        f"reference lights in band {band} (a back-pad clip?)")
    ref_s, tiled_s = float(ref.sum()), float(tiled.sum())
    assert ref_s > 1e-3, band
    assert tiled_s > 0.99 * ref_s, (band, tiled_s, ref_s)
    assert tiled_s <= 1.01 * ref_s + 1e-6, (band, tiled_s, ref_s)


@pytest.mark.slow
def test_spill_beyond_tile_edge_between_pb_and_pf():
    """The impulse centre sits 12 px BEFORE the front tile edge (edge 294,
    pb 7 < 12 < pf 15): its halo crosses the edge. An engine that reused the
    back pad (7) has NOTHING beyond edge + 5; the reference and the tiled
    engine both show the spill — per pixel (non-zero wherever the reference
    is non-zero) and within 1 % band L1."""
    _assert_band(_halo_pair(),
                 (slice(fes.TILE_EDGE + 1, fes.TILE_EDGE + 6),
                  slice(95, 106)))


@pytest.mark.slow
def test_light_1px_outside_tile_and_plane_end():
    """A 3x3 light whose top row is 1 px outside the tile edge, and the dense
    front plane ending 1 px outside it: output non-zero beyond the edge
    where the reference is non-zero (per pixel), within 1 % band L1."""
    pair = _halo_pair()
    edge = fes.TILE_EDGE
    for band in ((slice(edge + 1, edge + 4), slice(40, 43)),     # the light
                 (slice(edge + 1, edge + 2), slice(180, 260))):  # plane end
        _assert_band(pair, band)


@pytest.mark.slow
def test_corner_lights_annulus():
    """Front lights near each frame corner (radial_frac ~ 1 >= 0.9): the
    field-edge annulus is inside the ceilings (evaluate's edge region)."""
    res = tolerance.evaluate(_halo_pair()["reference"]["lin"],
                             _halo_pair()["tiled"]["lin"], tier="B",
                             ref8=_halo_pair()["reference"]["u8"],
                             test8=_halo_pair()["tiled"]["u8"])
    assert res["ok"], tolerance.summary(res)
    assert res["edge"]["max_e"][1] == 1e-5       # ceiling unchanged
    assert res["edge"]["p999_e"][1] == 1e-6


# ---------------------------------------------------------------------------
# N table, both front-K classes, mixed-N condition (G-C5 / fact 6)
# ---------------------------------------------------------------------------

def test_n_table_front_k_and_mixed_condition():
    # small-frame class: front K 31 -> N 324, T = 294 (the edge tested above)
    assert ts.tile_n_for_ksize(fes.BOX_F) == 324
    _T, tiles = ts.plan_tiles(fes.HALO_N, fes.HALO_N, fes.BOX_F, 324)
    assert _T == fes.TILE_EDGE
    assert ts.tile_n_for_ksize(fes.BOX_B) == 324      # back class at 1.0
    # mixed-N condition (fact 6): at long edge 2600 (pix_scale 2600/5712)
    # the front pass runs N 512 while the back pass stays N 324.
    ps = 2600.0 / 5712.0
    for front_box in (251, 243):
        k_f = max(3, int(round(front_box * ps)) | 1)
        assert k_f > 99, (front_box, k_f)
        assert ts.tile_n_for_ksize(k_f) == 512
    k_b = max(3, int(round(183 * ps)) | 1)
    assert k_b <= 99, k_b
    assert ts.tile_n_for_ksize(k_b) == 324
    # the N=512 front class also has a small-frame instance (box 219 at
    # pix_scale 1.0); the heavy render leg is the slow test below.
    assert ts.tile_n_for_ksize(219) == 512


@pytest.mark.slow
def test_n512_front_class_within_ceilings():
    """The N = 512 front class rendered small-frame (box 219 at pix_scale
    1.0): tiled vs reference within the ceilings."""
    outs = _render_pair(fes.dense_block(dp=0.6, light=15, box_f=219))
    res = tolerance.evaluate(outs["reference"]["lin"], outs["tiled"]["lin"],
                             tier="B")
    assert res["ok"], tolerance.summary(res)


@pytest.mark.slow
def test_n512_front_class_tile_edge_halo():
    """G-C5 tile-edge geometry ON the N = 512 class: box 219 keeps
    T = 512 - 219 + 1 = 294 = TILE_EDGE, so the impulse 12 px before the
    edge, the plane ending 1 px outside it and the light 1 px outside it
    all cross a real 512-class tile boundary; per-pixel spill agreement +
    ceilings."""
    pair = _render_pair(fes.tile_halo_scene(box_f=219))
    edge = fes.TILE_EDGE
    for band in ((slice(edge + 1, edge + 6), slice(95, 106)),        # spill
                 (slice(edge + 1, edge + 4), slice(40, 43)),         # light
                 (slice(edge + 1, edge + 2), slice(180, 260))):      # plane
        _assert_band(pair, band)
    res = tolerance.evaluate(pair["reference"]["lin"], pair["tiled"]["lin"],
                             tier="B")
    assert res["ok"], tolerance.summary(res)


# ---------------------------------------------------------------------------
# §2.3 refusals: exact text, exit 2, one `render:` line, no fallback
# ---------------------------------------------------------------------------

def _refusal_run(box_f, kernels_override=None, box_override=None):
    tensor = fes.make_engine_tensor(N_FR, box_f=box_f)
    if kernels_override is not None:
        tensor["front"]["kernels"] = kernels_override
    if box_override is not None:
        tensor["front"]["box"] = box_override
    u8 = fes.scene_image(N_FR, seed=5)
    depth = np.full((N_FR, N_FR), fes.FOCUS, dtype=np.float32)
    depth[45:52, 45:52] = fes.z_for_dp(0.6)          # front pixels
    mask = depth < np.float32(fes.FOCUS - 1e-9)
    img = u8.astype(np.float32) / 255.0

    def run():
        convolve.render(img, tensor, depth_m=depth, front_focus=True,
                        front_mask=mask, engine="tiled")
    return run


def test_front_k_257_refusal_cli_one_line_exit2(capsys):
    """Synthetic v2 tensor dict, front box 257 at pix_scale 1.0: one
    ``render:`` line, exit 2, the §2.3 text, no fallback (Q12b: a box >= 257
    returns to the user)."""
    run = _refusal_run(257)
    assert convolve.run_cli_render(run) == 2
    err = capsys.readouterr().err
    assert err == (
        "render: engine 'tiled' is not available for a front kernel "
        "side 257 > 255; use --engine reference\n"
    )


def test_non_square_front_kernel_refusal(capsys):
    kf = np.zeros((fes.R, 12, 15, 17), dtype=np.float32)
    kf[:, :, 7, 8] = 1.0
    run = _refusal_run(15, kernels_override=kf)
    assert convolve.run_cli_render(run) == 2
    err = capsys.readouterr().err
    assert err == (
        "render: engine 'tiled' is not available for a non-square "
        "front kernel (15x17); use --engine reference\n"
    )


def test_even_sided_front_kernel_refusal(capsys):
    kf = np.zeros((fes.R, 12, 16, 16), dtype=np.float32)
    kf[:, :, 8, 8] = 1.0
    run = _refusal_run(16, kernels_override=kf, box_override=16)
    assert convolve.run_cli_render(run) == 2
    err = capsys.readouterr().err
    assert err == (
        "render: engine 'tiled' is not available for an even-sided "
        "front kernel; use --engine reference\n"
    )


def test_non_square_front_kernel_refusal_3d(capsys):
    """The refusals are UNCONDITIONAL on the array rank: a 3-D (F, HxW)
    kernel stack with non-square last dims gets the same one-line refusal
    (no ``len(shape) == 4`` precondition exists in §2.3)."""
    kf = np.zeros((fes.R, 64, 66), dtype=np.float32)
    kf[:, 32, 33] = 1.0
    run = _refusal_run(64, kernels_override=kf)
    assert convolve.run_cli_render(run) == 2
    err = capsys.readouterr().err
    assert err == (
        "render: engine 'tiled' is not available for a non-square "
        "front kernel (64x66); use --engine reference\n"
    )


def test_even_sided_front_kernel_refusal_3d(capsys):
    """Same for the even-sided check at rank 3 (even-square last dims)."""
    kf = np.zeros((fes.R, 64, 64), dtype=np.float32)
    kf[:, 32, 32] = 1.0
    run = _refusal_run(64, kernels_override=kf)
    assert convolve.run_cli_render(run) == 2
    err = capsys.readouterr().err
    assert err == (
        "render: engine 'tiled' is not available for an even-sided "
        "front kernel; use --engine reference\n"
    )


def test_refusal_only_for_tiled_engine():
    """The refusal is the ENGINE rule: the same tensor renders on the
    reference engine (front pass runs, no refusal) — never a fallback, and
    the reference path stays available for oversized front boxes."""
    tensor = fes.make_engine_tensor(N_FR, box_f=257)
    # tiny kernels keep the leg cheap; the refusal test uses the real shape
    tensor["front"]["kernels"] = np.zeros_like(tensor["front"]["kernels"])
    tensor["front"]["kernels"][:, :, 128, 128] = 1.0   # delta-like, odd box
    u8 = fes.scene_image(N_FR, seed=6)
    depth = np.full((N_FR, N_FR), fes.FOCUS, dtype=np.float32)
    depth[45:52, 45:52] = fes.z_for_dp(0.6)
    mask = depth < np.float32(fes.FOCUS - 1e-9)
    img = u8.astype(np.float32) / 255.0
    with contextlib.redirect_stdout(io.StringIO()):
        _u8, lin = convolve.render(img, tensor, depth_m=depth,
                                   front_focus=True, front_mask=mask,
                                   engine="reference")
    assert lin.shape == (N_FR, N_FR, 3)
