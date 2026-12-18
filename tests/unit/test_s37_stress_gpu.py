"""s37 Tier C, package C4 (locked-spec-s37-engines.md section 2.4, section 3 C4):
the STRESS family of the gpu engine (MLX, float32 spectra) on the v3 grid under
``back_blend="tent"`` and ``box_parity="odd"``, gated by the gpu ratio rule

    (gpu error vs float64 truth) / (reference error vs the same truth) <= 7.0

on p99.9 of e (user ruling 2026-11-14), full frame AND the field-edge annulus;
the per-pixel max is printed, never gated. Same rows, same truth
(``tests/fixtures/s37_truth.py``) and same validity obligations as
``test_s37_stress_tiled.py``; the FRONT rows keep the 7.0 floor of the
G-C9 per-region ``max()`` (same-scene CONTROL ratio, gather-level ratio
measured with the gpu gather on the same code).

Run in the separate env with ``export ISUMMICRON_REQUIRE_GPU=1`` (a missing
mlx / Metal is then a hard failure, not a skip). The ``_need_gpu`` guard runs
inside each test, never at import; no ``pytest.importorskip("mlx")``. The fast
tests need no mlx and run in ``isummicron``.
"""
from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest

import summicron.render.convolve as cv
from tests.fixtures import s37_truth as T

ROOT = Path(__file__).resolve().parents[2]
V3CLEAN = ROOT / "runs" / "s37" / "tensors" / "v3clean"
ENGINE = "gpu"
LENSES = ("35", "50")
_REQUIRE_GPU = os.environ.get("ISUMMICRON_REQUIRE_GPU") == "1"


def _need_gpu(require=None):
    """Fail hard under ISUMMICRON_REQUIRE_GPU=1, skip otherwise, when the gpu
    engine is unavailable (mlx / Metal)."""
    from summicron.render import _engine_gpu
    reason = _engine_gpu.availability()
    if reason is not None:
        if _REQUIRE_GPU if require is None else require:
            pytest.fail(f"ISUMMICRON_REQUIRE_GPU=1 but the gpu engine is unavailable: {reason}")
        pytest.skip(f"gpu engine unavailable on this machine: {reason}")


# ---------------------------------------------------------------------------
# FAST (no mlx)
# ---------------------------------------------------------------------------

def test_need_gpu_guard_fails_hard_when_required_and_skips_otherwise(monkeypatch):
    from summicron.render import _engine_gpu
    monkeypatch.setattr(_engine_gpu, "availability", lambda: "no metal (planted)")
    with pytest.raises(pytest.fail.Exception, match="ISUMMICRON_REQUIRE_GPU=1"):
        _need_gpu(require=True)
    with pytest.raises(pytest.skip.Exception):
        _need_gpu(require=False)
    monkeypatch.setattr(_engine_gpu, "availability", lambda: None)
    _need_gpu(require=True)


def _planted_arrays(seed=8):
    rng = np.random.default_rng(seed)
    truth = 1.0 + rng.uniform(0.0, 1.0, (64, 80, 3))
    err = rng.uniform(1e-7, 5e-5, (64, 80, 3)) * rng.choice([-1.0, 1.0], (64, 80, 3))
    return truth, truth + err


def test_planted_render_k8_fails_gpu_rule_k1_k2_pass():
    truth, ref = _planted_arrays()
    for k in (1.0, 2.0):
        T.assert_render_ratio(truth, ref, truth + k * (ref - truth), f"planted k={k:g} gpu",
                              ceiling=T.GPU_RATIO_CEILING)
    with pytest.raises(AssertionError):
        T.assert_render_ratio(truth, ref, truth + 8.0 * (ref - truth), "planted k=8 gpu",
                              ceiling=T.GPU_RATIO_CEILING)


def test_planted_gather_k8_fails_gpu_rule_k1_passes():
    t = T.tiny_v3_tensor()
    img, depth, _m = T.tiny_scene()
    kw = T.gather_kw(img, depth, tensor=t, K=17, ps=0.5, gain=2.0)
    ref5, _ = T.run_engine_gather("reference", kw)
    td, tb = T.truth_gather_s37(kw, box_parity="odd")

    def planted(k):
        return (td + k * (ref5[0] - td), tb + k * (ref5[1] - tb), ref5[2], ref5[3], ref5[4])

    T.assert_stress_s37(kw, ref5, planted(1.0), "planted k=1 gpu", box_parity="odd",
                        ceiling=T.GPU_RATIO_CEILING, tier="C")
    with pytest.raises(AssertionError):
        T.assert_stress_s37(kw, ref5, planted(8.0), "planted k=8 gpu", box_parity="odd",
                            ceiling=T.GPU_RATIO_CEILING, tier="C")


def test_gpu_rule_constants():
    assert T.ceiling_of("gpu") == 7.0 and T.ceiling_of("tiled") == 1.5
    assert T.tier_of("gpu") == "C" and T.tier_of("tiled") == "B"


# ---------------------------------------------------------------------------
# gpu rows (slow + gpu)
# ---------------------------------------------------------------------------

@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("name", list(T.GATHER_STRESS))
@pytest.mark.parametrize("lens", LENSES)
def test_gather_stress_forced_tiles(lens, name):
    _need_gpu()
    kw = T.gather_stress_case(name, 260, 220, lens)
    T.gather_row(ENGINE, kw, f"{name} 260x220 N=96 lens {lens}", tile_n=96)


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("name", list(T.GATHER_STRESS))
@pytest.mark.parametrize("lens", LENSES)
def test_gather_stress_production_n(lens, name):
    _need_gpu()
    kw = T.gather_stress_case(name, 700, 640, lens)
    T.gather_row(ENGINE, kw, f"{name} 700x640 N=324 lens {lens}")


_PS_K17 = 16.0 / 183.0


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("hw", [(130, 110), (110, 130)])
@pytest.mark.parametrize("lens", LENSES)
def test_gather_hdr16_dense_light_field(lens, hw):
    _need_gpu()
    h, w = hw
    rng = np.random.default_rng(11)
    img = T.noise_image(h, w, 11)
    for _ in range(10):
        y, x = int(rng.integers(1, h - 4)), int(rng.integers(1, w - 4))
        img[y:y + 3, x:x + 3] = 16.0
    t = T.v3_synth_tensor(lens)
    kw = T.gather_kw(img, T.ramp_depth(h, w, t["object_distances_m"]), tensor=t, K=17,
                     ps=_PS_K17, gain=2.0)
    T.gather_row(ENGINE, kw, f"hdr16 dense lens {lens} {hw}", tile_n=43)


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("lens", LENSES)
def test_gather_extreme_highlight_1e3(lens):
    _need_gpu()
    h, w = 90, 80
    img = T.noise_image(h, w, 1, 0.0, 0.5)
    img[44:47, 38:41] = 1e3
    t = T.v3_synth_tensor(lens)
    od = t["object_distances_m"]
    depth = np.broadcast_to(np.geomspace(od[0], od[-1], w, dtype=np.float32)[None, :], (h, w)).copy()
    kw = T.gather_kw(img, depth, tensor=t, K=17, ps=_PS_K17, gain=2.0)
    T.gather_row(ENGINE, kw, f"extreme amp 1000 lens {lens}", tile_n=40)


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("hw", [(360, 320), (320, 360)])
def test_gather_lens50_ldr_peak_dense_small_frame(hw):
    _need_gpu()
    from tests.unit.test_s33_tiled_field_character import build_chart
    t = T.v3_synth_tensor("50")
    img, depth, _ = build_chart(*hw, 1.0, n_lights=16, tensor=t)
    kw = T.gather_kw(img, depth, tensor=t, K=67, ps=T.PS_2048, gain=None)
    ref5, _ = T.run_engine_gather("reference", kw)
    assert float(ref5[1].max()) > 0.01
    T.gather_row(ENGINE, kw, f"lens50 ldr_peak dense {hw}", tile_n=128)


def _front_rows():
    from tests.unit import test_s35_front_stress as s35
    out = []
    for lens in LENSES:
        for name in s35.STRESS_FRONT:
            only = s35.LENS_ONLY.get(name)
            if only and lens not in only:
                continue
            out.append(pytest.param(lens, name, id=f"lens{lens}-{name}"))
    return out


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("lens,name", _front_rows())
def test_stress_family_front_layers(lens, name):
    _need_gpu()
    T.front_row(ENGINE, name, lens, "small")


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("lens", LENSES)
def test_stress_scale_row_pix_scale_1(lens):
    _need_gpu()
    from tests.unit import test_s35_front_stress as s35
    sc = T.front_stress_scene(lens, "l1g8_hdr16", "ps1", control=False)
    s35._assert_ps1_scale(lens, sc)
    T.front_row(ENGINE, "l1g8_hdr16", lens, "ps1")


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("lens", LENSES)
def test_stress_scale_row_mixed_n(lens):
    _need_gpu()
    from tests.unit import test_s35_front_stress as s35
    sc = T.front_stress_scene(lens, "l1g8_hdr16", "mixed", control=False)
    s35._assert_mixed_scale(lens, sc)
    T.front_row(ENGINE, "l1g8_hdr16", lens, "mixed")


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("kind", list(T.TENT_ROWS))
@pytest.mark.parametrize("lens", LENSES)
def test_tent_rows(lens, kind):
    _need_gpu()
    T.tent_row(ENGINE, kind, lens)


@pytest.mark.slow
@pytest.mark.gpu
@pytest.mark.parametrize("lens", LENSES)
def test_real_v3clean_row(lens):
    import json
    _need_gpu()
    man = V3CLEAN / "manifest.json"
    if not man.exists():
        pytest.skip(f"v3clean manifest not present: {man}")
    entry = json.loads(man.read_text())["tensors"][lens]
    p = V3CLEAN / Path(entry["file"]).name
    if not p.exists():
        pytest.skip(f"v3clean tensor not present: {p.name}")
    T.front_row(ENGINE, "l1g8_hdr16", lens, "small", tensor=cv.load_tensor(p))
