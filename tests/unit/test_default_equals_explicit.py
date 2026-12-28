"""SLOW: a default render equals the explicit-flag render.

The default look (physical gain, l1 bright stamp, diopter mapping on the
built-in depth, the input's own tone) must be byte-identical to spelling every
flag out against the same shipped artifact. Compared on the bench photo
(canonical flags) and on the kitchen image (no flags), for both lenses: JPEG
md5, the 8-bit pixels and ``output_linear``. Two routes to the same bytes do not
depend on the size, so this runs at 512 px on the exact engine.

The negative controls (one switch off changes the picture) run at 2048 px on the
tiled engine and share one default render per tap.
"""
from __future__ import annotations

import hashlib
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from summicron.render._artifacts import default_tensor_path
from summicron.render._bench import G1_FOCUS_XY, G1_IMAGE

ROOT = Path(__file__).resolve().parents[2]
KITCHEN = "iphoneImage/Demo_input.HEIC"
KITCHEN_XY = (0.40, 0.39)

pytestmark = pytest.mark.slow


def _scene(name, lens):
    from summicron.render.api import RenderOptions

    if name == "g1":
        return RenderOptions.canonical_bench(ROOT / G1_IMAGE, G1_FOCUS_XY, lens=lens,
                                             downres=512, return_linear=True)
    return RenderOptions(image_path=ROOT / KITCHEN, focus_xy=KITCHEN_XY, lens=lens,
                         downres=512, return_linear=True)


@pytest.mark.parametrize("lens", ["35", "50"])
@pytest.mark.parametrize("scene", ["g1", "kitchen"])
def test_default_equals_explicit(tmp_path, scene, lens):
    if sys.platform != "darwin":
        pytest.skip("needs macOS (HDR loader)")
    img = ROOT / (G1_IMAGE if scene == "g1" else KITCHEN)
    if not img.exists():
        pytest.skip("sample images not shipped")
    from summicron.render.api import render_image

    out_d, out_e = tmp_path / "d.jpg", tmp_path / "e.jpg"
    default = replace(_scene(scene, lens), out_path=out_d)
    explicit = replace(
        default, lens=None, tensor_path=default_tensor_path(lens),
        depth_source="lidar", hdr_source="macos", depth_guided="on",
        depth_mapping="diopter", depth_gain=1.0, tonemap="input-lut",
        bright_stamp="l1", front_focus=True,
        back_blend="tent", box_parity="odd", out_path=out_e,
    )
    r_d = render_image(default, on_progress=lambda m: None)
    r_e = render_image(explicit, on_progress=lambda m: None)
    assert r_d.diagnostics.resolved["tonemap"] == "input-lut"
    assert r_d.diagnostics.resolved["depth_mapping"] == "diopter"
    assert hashlib.md5(out_d.read_bytes()).hexdigest() == \
        hashlib.md5(out_e.read_bytes()).hexdigest()
    assert np.array_equal(r_d.output_u8, r_e.output_u8)
    assert np.array_equal(r_d.output_linear, r_e.output_linear)


# The kitchen image tapped on a near thing: almost every pixel is in front of focus.
FRONT_XY = (0.90, 0.60)


@pytest.fixture(scope="module")
def default_render():
    """``get(focus_xy)`` -> (options, result) of the default lens 35 render at
    2048 px on the tiled engine; each tap is rendered once for the module."""
    done = {}

    def get(focus_xy):
        if sys.platform != "darwin":
            pytest.skip("needs macOS (HDR loader)")
        img = ROOT / KITCHEN
        if not img.exists():
            pytest.skip("sample images not shipped")
        if focus_xy not in done:
            from summicron.render.api import RenderOptions, render_image

            opts = RenderOptions(image_path=img, focus_xy=focus_xy, lens="35", downres=2048,
                                 engine="tiled", return_linear=True, save=False)
            done[focus_xy] = (opts, render_image(opts, on_progress=lambda m: None))
        return done[focus_xy]

    return get


def _assert_changes_the_render(default_render, focus_xy, **off):
    from summicron.render.api import render_image

    opts, r_def = default_render(focus_xy)
    r_off = render_image(replace(opts, **off), on_progress=lambda m: None)
    assert float(np.abs(r_def.output_linear - r_off.output_linear).max()) > 0.0
    assert not np.array_equal(r_def.output_u8, r_off.output_u8)


def test_front_focus_false_differs_from_default_on_front_scene(default_render):
    """Negative control: the default is front_focus=True, so turning it off
    must change the render on a scene with front pixels (kitchen tap
    0.90 0.60 has 99 % of its pixels nearer than the focus)."""
    assert default_render(FRONT_XY)[0].front_focus is True
    _assert_changes_the_render(default_render, FRONT_XY, front_focus=False)


def test_flip_defaults_are_tent_and_odd():
    """RenderOptions flips both switches; render() keeps legacy."""
    import inspect

    from summicron.render.api import RenderOptions
    from summicron.render.convolve import render

    ro = RenderOptions(image_path=ROOT / KITCHEN, focus_xy=KITCHEN_XY)
    assert ro.back_blend == "tent"
    assert ro.box_parity == "odd"
    sig = inspect.signature(render).parameters
    assert sig["back_blend"].default == "legacy"
    assert sig["box_parity"].default == "legacy"


@pytest.mark.parametrize("switch", ["back_blend", "box_parity"])
def test_legacy_switch_differs_from_default(default_render, switch):
    """Negative control (one per switch): the default is tent + odd, so passing
    the legacy value of either switch must change the render on the kitchen image
    (tap 0.40 0.39, lens 35, 2048 px)."""
    _assert_changes_the_render(default_render, KITCHEN_XY, **{switch: "legacy"})
