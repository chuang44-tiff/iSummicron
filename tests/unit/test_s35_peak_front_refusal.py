"""OB-16 ruling A (user 2026-12-02, RULINGS STOP-EYE item 7): the peak bright
stamp is refused when the front pass runs.

(a) the pure helper truth table; (b) direct render() on all engines, before
any gather; (c) the API on the kitchen (slow); (d) the CLI one-line exit 2;
(e)-(h) the cases that must keep rendering: switch OFF, default L1, a
front-free scene, a v1 tensor.
"""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import numpy as np
import pytest

from summicron.render import convolve
from summicron.render._resolve import PEAK_FRONT_REFUSAL, refuse_peak_front
from summicron.render.api import RenderOptions, render_image
from tests.fixtures import front_engine_scenes as fes

N = 96
ROOT = Path(__file__).resolve().parents[2]
KITCHEN = ROOT / "iphoneImage" / "Demo_input.HEIC"
TENSOR_V2 = ROOT / "runs" / "s35_front" / "tensors" / "v2"
MANIFEST = ROOT / (
    "doc/plan/phase2/section35_front-focus-053/tensors-v2-manifest.json"
)
EXACT = (
    "--bright-stamp peak is refused with front focus on (the peak stamp does "
    "not conserve front-light energy); use --bright-stamp l1 (the default; "
    "render(): a float bright_stamp_gain) or, Python API only, "
    "front_focus=False"
)


@pytest.fixture(autouse=True)
def _live_modules():
    import importlib
    globals()["convolve"] = importlib.import_module(
        "summicron.render.convolve")
    yield


def _scene(front=True):
    tensor = fes.make_engine_tensor(N)
    u8 = fes.scene_image(N)
    fes.put_light(u8, (48, 48), 15, 200)
    depth = np.full((N, N), fes.FOCUS, dtype=np.float32)
    if front:
        depth[41:56, 41:56] = fes.z_for_dp(0.6)
    mask = depth < np.float32(fes.FOCUS - 1e-9)
    assert bool(mask.any()) == front
    return tensor, u8.astype(np.float32) / 255.0, depth, mask


def _render(tensor, img, depth, mask, *, front_focus=True, gain=None,
            thresh=0.5, engine="reference", stats=None, lines=None):
    with contextlib.redirect_stdout(io.StringIO()):
        return convolve.render(
            img, tensor, depth_m=depth, front_focus=front_focus,
            front_mask=mask, bright_thresh=thresh, bright_stamp_gain=gain,
            engine=engine, stats=stats,
            on_progress=(lines.append if lines is not None else None))


def test_a_helper_truth_table():
    assert PEAK_FRONT_REFUSAL == EXACT
    with pytest.raises(ValueError) as ei:
        refuse_peak_front(True, None, 0.5)
    assert str(ei.value) == EXACT
    refuse_peak_front(False, None, 0.5)
    refuse_peak_front(True, 2.0, 0.5)
    refuse_peak_front(True, None, 1e9)


def _gather_must_not_run(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("a gather ran before the peak-front refusal")
    for name in ("_layered_gather_diffuse", "_apply_kernel",
                 "_scatter_one_slab_fixed_d_basis", "_pixel_guard",
                 "_memory_guard"):
        if hasattr(convolve, name):
            monkeypatch.setattr(convolve, name, boom)


@pytest.mark.parametrize("engine", [
    "reference", "tiled", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_b_render_refuses_before_any_gather(monkeypatch, engine):
    if engine == "gpu":
        from summicron.render import _engine_gpu
        reason = _engine_gpu.availability()
        if reason is not None:
            pytest.skip(f"gpu engine unavailable: {reason}")
    tensor, img, depth, mask = _scene()
    _gather_must_not_run(monkeypatch)
    with pytest.raises(ValueError) as ei:
        _render(tensor, img, depth, mask, engine=engine)
    assert str(ei.value) == EXACT


@pytest.mark.slow
def test_c_api_refuses_peak_on_kitchen(tmp_path):
    if not KITCHEN.is_file():
        pytest.skip(f"kitchen scene absent: {KITCHEN}")
    import json
    if not MANIFEST.is_file():
        pytest.skip("v2 manifest absent")
    p = TENSOR_V2 / json.loads(MANIFEST.read_text())["lenses"]["35"]["file"]
    if not p.is_file():
        pytest.skip(f"v2 tensor missing: {p}")
    opts = RenderOptions(
        image_path=KITCHEN, tensor_path=p, focus_xy=(0.90, 0.60),
        downres=512, bright_stamp="peak", front_focus=True, save=False,
        out_dir=tmp_path / "o")
    with pytest.raises(ValueError) as ei:
        with contextlib.redirect_stdout(io.StringIO()):
            render_image(opts)
    assert str(ei.value) == EXACT


def test_d_cli_one_line_exit2(capsys):
    tensor, img, depth, mask = _scene()

    def run():
        convolve.render(img, tensor, depth_m=depth, front_focus=True,
                        front_mask=mask, bright_thresh=0.5)

    assert convolve.run_cli_render(run) == 2
    err = capsys.readouterr().err
    assert err == f"render: {EXACT}\n"
    assert err.count("\n") == 1


def test_e_switch_off_peak_equals_no_mask():
    tensor, img, depth, mask = _scene()
    off = _render(tensor, img, depth, mask, front_focus=False)
    none = _render(tensor, img, depth, None, front_focus=False)
    assert off[0].tobytes() == none[0].tobytes()
    assert off[1].tobytes() == none[1].tobytes()


def test_f_default_l1_on_renders_front_pass():
    tensor, img, depth, mask = _scene()
    lines = []
    _render(tensor, img, depth, mask, gain=2.0, lines=lines)
    fp = [l for l in lines if l.startswith("  front-pass:")]
    assert fp
    m = re.search(r"active_front_slabs=(\d+)/", fp[0])
    assert m and int(m.group(1)) >= 1


def test_g_on_peak_front_free_equals_off():
    tensor, img, depth, mask = _scene(front=False)
    on = _render(tensor, img, depth, mask, front_focus=True)
    off = _render(tensor, img, depth, mask, front_focus=False)
    assert on[0].tobytes() == off[0].tobytes()
    assert on[1].tobytes() == off[1].tobytes()


def test_h_on_peak_v1_tensor_renders():
    tensor, img, depth, mask = _scene()
    tensor.pop("front")
    tensor["schema_version"] = "1.0"
    u8, lin = _render(tensor, img, depth, mask, front_focus=True)
    assert np.isfinite(lin).all()
