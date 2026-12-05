"""s35 B3: the front-over composite under ``occlusion_compositing="on"``.

locked-spec-s35-composite.md §2.1 (the order: ON's occlusion output is the
``back_out`` the composite blends onto), §2.4/OB-4 (V2b is OFF-only — under
ON the behind stays B unchanged), §2.5 (outside S a byte copy) and the A5 ON
rule (every pixel farther than the back pad + 1 px from any front pixel
satisfies |d| <= 1e-6 * max(ref, 1) on the linear output — here re-derived
as the S-band copy rule, the band being max(pf, pb) + 1 per OB-8).
Shared scene/tensor builders come from ``test_s35_front_composite``.
"""
from __future__ import annotations

import contextlib
import io

import numpy as np
import pytest

from summicron.render import convolve
from summicron.render import _front as front_mod
from tests.fixtures import front_truth as ft

from tests.unit.test_s35_front_composite import (
    FOCUS, N, RTOL_E, block_scene, render_it, support_of,
)


def _front_disabled_on_ref(tensor, u8, depth, mask):
    """The SAME ON back pass with the front pass off: the depth the engine
    would force internally (front pixels -> focus) is applied by hand, so
    the two renders run the identical back pipeline."""
    depth_back = np.where(mask, np.float32(FOCUS), depth).astype(np.float32)
    with contextlib.redirect_stdout(io.StringIO()):
        return render_it(tensor, u8, depth_back, None, occlusion="on")


def test_on_never_runs_v2b():
    """§2.4/OB-4: the V2b gathers are OFF-only. Under ON calling
    _v2b_behind at all is a bug, so the stub RAISES."""
    tensor, u8, depth, mask = block_scene(0.3, light=5)
    orig = convolve._v2b_behind

    def boom(**kw):
        raise AssertionError("_v2b_behind must not run under ON")

    convolve._v2b_behind = boom
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            _, lin = render_it(tensor, u8, depth, mask, occlusion="on")
    finally:
        convolve._v2b_behind = orig
    assert np.isfinite(lin).all()
    with contextlib.redirect_stdout(io.StringIO()):   # OFF still calls it
        render_it(tensor, u8, depth, mask, occlusion="off")


def test_on_composite_sits_after_the_snap_on_the_on_output():
    """§2.1 order: the front composite is the LAST thing — the ``back_out``
    it receives is byte-identical to the full ON (occlusion) output of the
    same back pipeline (post gates, post snap), so the composite can only
    run after them."""
    tensor, u8, depth, mask = block_scene(0.6, light=21, seed=71)
    captured = []
    real = front_mod.front_composite

    def spy(**kw):
        captured.append(np.array(kw["back_out"], copy=True))
        return real(**kw)

    front_mod.front_composite = spy
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            _, lin = render_it(tensor, u8, depth, mask, occlusion="on")
    finally:
        front_mod.front_composite = real
    assert len(captured) == 1
    (_, ref) = _front_disabled_on_ref(tensor, u8, depth, mask)
    assert captured[0].tobytes() == ref.tobytes(), (
        "back_out must be the finished ON output, snap and gates included")


def test_on_front_pixels_are_composited_not_copied():
    """The composite still runs under ON: the normalised scatter AVERAGES
    the neighbourhood (a dark inset inside a bright block renders GREY),
    while an output that merely copied the ON back pixels would keep every
    pixel sharp. A uniform block would not discriminate (the normalised
    single-value mean restores the block value), so the fixture has
    structure."""
    # the block must span the front-kernel footprint (lobes at 6-14 px):
    # a 5 px block sits inside the single-source restoration regime and the
    # normalised scatter legitimately reproduces it sharp.
    tensor, u8, depth, mask = block_scene(0.6, light=21, seed=73)
    u8[47:50, 47:50] = 8                    # dark 3x3 inset, block centre
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin = render_it(tensor, u8, depth, mask, occlusion="on")
    (_, ref) = _front_disabled_on_ref(tensor, u8, depth, mask)
    d = float(np.max(np.abs(lin[mask] - ref[mask])))
    assert d > 0.05, d


def test_on_outside_support_is_byte_identical():
    """§2.5 + the A5 ON rule: outside S (the composite support, band
    max(pf,pb)+1 per OB-8) the output is a byte copy of the ON back output;
    every pixel beyond S keeps |d| <= 1e-6 * max(ref, 1)."""
    # B4 V2c: brighter dark-ish frame so the §2.6 energy gate holds (see
    # BASE_V2C in test_s35_front_composite.py); the assertion is unchanged.
    tensor, u8, depth, mask = block_scene(0.6, light=5, seed=77, base=40)
    S = support_of(mask)
    with contextlib.redirect_stdout(io.StringIO()):
        _, lin = render_it(tensor, u8, depth, mask, occlusion="on")
    (_, ref) = _front_disabled_on_ref(tensor, u8, depth, mask)
    assert (~S).any()
    assert lin[~S].tobytes() == ref[~S].tobytes()
    # the A5 bound applies BEYOND the composite support S: inside S \ band
    # (band = back reach pb + 1) the composite legitimately changes pixels,
    # so that annulus must not enter the far-field set.
    far = ~S
    e = ft.e_metric(lin[far], ref[far]).max()
    assert float(e) <= RTOL_E


def test_on_stats_and_composite_line_present():
    """§2.6/§2.7 under ON: stats keys and the one new line, same texts."""
    tensor, u8, depth, mask = block_scene(0.3, light=5, seed=79)
    st = {}
    lines = []
    with contextlib.redirect_stdout(io.StringIO()):
        render_it(tensor, u8, depth, mask, occlusion="on", stats=st,
                  on_progress=lines.append)
    for key in ("front_support_px", "front_coverage_min", "front_coverage_max",
                "front_den_min", "front_out_min", "front_energy_ratio"):
        assert key in st, key
    fc = [l for l in lines if l.startswith("  front-composite:")]
    assert len(fc) == 1
    assert f"coverage_min={st['front_coverage_min']:.4f}" in fc[0]


def test_on_front_free_stays_silent_and_identical():
    """E6/G-B9 under ON: an all-False front mask adds no line, no stats."""
    tensor, u8 = block_scene(0.3, light=5)[:2]
    depth = np.full((N, N), FOCUS, dtype=np.float32)
    empty = np.zeros((N, N), dtype=bool)
    st = {}
    lines = []
    with contextlib.redirect_stdout(io.StringIO()):
        render_it(tensor, u8, depth, empty, occlusion="on", stats=st,
                  on_progress=lines.append)
    assert not [l for l in lines if l.startswith("  front-")]
    assert not [k for k in st if k.startswith("front")]


def test_on_B_prime_is_back_out_not_B_m():
    """§2.5: under ON the caller passes B_m=None, so B' is exactly back_out
    (the V2b masked behind must not reach the composite)."""
    tensor, u8, depth, mask = block_scene(0.6, light=21, seed=83)
    captured = {}
    real = front_mod.front_composite

    def spy(**kw):
        captured["B_m"] = kw["B_m"]
        res = real(**kw)
        captured["back_out"] = kw["back_out"]
        captured["B_prime"] = res["B_prime"]
        return res

    front_mod.front_composite = spy
    try:
        with contextlib.redirect_stdout(io.StringIO()):
            render_it(tensor, u8, depth, mask, occlusion="on")
    finally:
        front_mod.front_composite = real
    assert captured["B_m"] is None
    assert captured["B_prime"].tobytes() == captured["back_out"].tobytes()


# ---------------------------------------------------------------------------
# slow: the same ON properties on the real v2 tensors
# ---------------------------------------------------------------------------

from tests.unit.test_s35_front_composite import _v2   # noqa: E402


@pytest.mark.slow
@pytest.mark.parametrize("lens", ["35", "50"])
def test_on_real_tensors_v2b_silent_and_band(lens):
    t = _v2(lens)
    od = np.asarray(t["object_distances_m"], dtype=np.float64)
    focus = float(od[0])
    fdp = np.asarray(t["front"]["signed_diopters"], dtype=np.float64)
    n = 256
    u8 = np.full((n, n, 3), 40, dtype=np.uint8)
    u8[100:140, 90:130] = 190
    depth = np.full((n, n), focus, dtype=np.float32)
    depth[100:140, 90:130] = np.float32(1.0 / (1.0 / focus + float(fdp[1])))
    depth[:, :60] = np.float32(1.0 / (1.0 / focus + float(fdp[-1])))
    mask = depth < np.float32(focus - 1e-9)
    calls = []
    orig = convolve._v2b_behind
    convolve._v2b_behind = lambda **kw: calls.append(1) or orig(**kw)
    try:
        st = {}
        with contextlib.redirect_stdout(io.StringIO()):
            _, lin = render_it(t, u8, depth, mask, occlusion="on", stats=st)
        assert calls == [], "V2b must not run under ON (real tensor)"
    finally:
        convolve._v2b_behind = orig
    assert np.isfinite(lin).all() and (lin >= 0).all()
    ps = n / int(t["corpus_ref_long_edge"])
    kf = max(3, int(round(int(t["front"]["box"]) * ps) | 1)) if ps < 0.95 \
        else int(t["front"]["box"])
    kb = max(3, int(round(int(t["kernels"].shape[-1]) * ps) | 1)) \
        if ps < 0.95 else int(t["kernels"].shape[-1])
    S = support_of(mask, kf // 2, kb // 2)
    assert st["front_support_px"] == int(S.sum())
    depth_back = np.where(mask, np.float32(focus), depth).astype(np.float32)
    with contextlib.redirect_stdout(io.StringIO()):
        _, ref = render_it(t, u8, depth_back, None, occlusion="on")
    assert lin[~S].tobytes() == ref[~S].tobytes()
