"""Full-size check of the two CPU engines on the default look (SLOW, native).

The exact engine (``reference``) and the fast one (``tiled``) render the same
kitchen photo at its full size, and must agree within the ceilings the tiled
engine is held to at smaller sizes. It takes tens of minutes: the exact engine
is slow at full size.
"""
from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from tests.fixtures import tolerance

ROOT = Path(__file__).resolve().parents[2]
KITCHEN = ROOT / "iphoneImage" / "Demo_input.HEIC"
KITCHEN_XY = (0.40, 0.39)

pytestmark = [pytest.mark.slow, pytest.mark.native]


def test_full_size_tiled_matches_reference_on_the_default_look():
    if sys.platform != "darwin":
        pytest.skip("needs macOS (HDR loader)")
    if not KITCHEN.exists():
        pytest.skip("sample images not shipped")
    from summicron.render.api import RenderOptions, render_image

    base = RenderOptions(image_path=KITCHEN, focus_xy=KITCHEN_XY, lens="35",
                         return_linear=True, save=False)
    ref = render_image(base, on_progress=lambda m: None)
    lines = []
    got = render_image(replace(base, engine="tiled"), on_progress=lines.append)
    assert ref.output_u8.shape[:2] == (5712, 4284), "the render is not full size"
    # two different routes never give the same floats: equal arrays would mean the
    # second render did not run on the tiled engine
    assert not np.array_equal(ref.output_linear, got.output_linear)
    res = tolerance.evaluate(ref.output_linear, got.output_linear, "B",
                             ref8=ref.output_u8, test8=got.output_u8)
    print(tolerance.summary(res))
    assert res["ok"], tolerance.summary(res)
