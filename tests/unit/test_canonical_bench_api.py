"""In-process canonical bench via ``RenderOptions.canonical_bench``.

SLOW (real HEIC + Core Image). The shared ``g1_render`` fixture (conftest) must
reproduce the pinned md5 and surface non-zero diagnostics, with ``center_ssim``
(``== focus_fidelity['ssim_band']``) and ``return_linear`` not perturbing the u8
output. Occlusion on is checked at 512 px.
"""
from __future__ import annotations

import hashlib
import os
import subprocess
import sys
from pathlib import Path

import pytest

from summicron.render._bench import CANONICAL_FLAGS, G1_FOCUS_XY, G1_IMAGE, G1_MD5

ROOT = Path(__file__).resolve().parents[2]
IMAGE = ROOT / G1_IMAGE

pytestmark = pytest.mark.slow


def _md5(p: Path) -> str:
    return hashlib.md5(p.read_bytes()).hexdigest()


def _skip_unless_ready():
    if not IMAGE.exists():
        pytest.skip(f"canonical image missing: {IMAGE}")
    if sys.platform != "darwin":
        pytest.skip("canonical bench needs macOS Core Image")


def _assert_diagnostics(res):
    assert res.diagnostics.bright_pixels_pct > 0.0
    assert res.diagnostics.alpha_mean > 0.0
    ff = res.diagnostics.focus_fidelity
    assert ff is not None
    assert res.diagnostics.center_ssim is not None
    assert res.diagnostics.center_ssim == ff["ssim_band"]


@pytest.mark.pin
def test_canonical_bench_api_md5_and_diagnostics(g1_render):
    res = g1_render.result
    assert g1_render.out.exists() and res.output_path == g1_render.out
    assert _md5(g1_render.out) == G1_MD5
    _assert_diagnostics(res)


@pytest.mark.pin
def test_canonical_bench_api_return_linear_keeps_u8_md5(g1_render):
    assert g1_render.result.output_linear is not None
    assert _md5(g1_render.out) == G1_MD5


def test_canonical_bench_api_occlusion_on_diagnostics_and_cli_bytes(tmp_path):
    """Occlusion on, 512 px: diagnostics are filled in and the API writes the
    same bytes as the command line. The full-size pin of this mode is in
    ``test_back_compat_canonical.py``."""
    _skip_unless_ready()
    from summicron.render.api import RenderOptions, render_image

    out = tmp_path / "api.jpg"
    opts = RenderOptions.canonical_bench(
        IMAGE, G1_FOCUS_XY, out_path=out, occlusion_compositing="on", downres=512
    )
    res = render_image(opts)
    assert out.exists() and res.output_path == out
    _assert_diagnostics(res)

    flags = list(CANONICAL_FLAGS)
    flags[flags.index("--downres") + 1] = "512"
    cli = tmp_path / "cli.jpg"
    subprocess.run(
        [sys.executable, "-m", "summicron.render.convolve", "--image", str(IMAGE), *flags,
         "--focus-xy", *(str(v) for v in G1_FOCUS_XY), "--occlusion-compositing", "on",
         "--output", str(cli)],
        check=True, capture_output=True, cwd=str(ROOT), timeout=900,
        env={**os.environ, "PYTHONPATH": str(ROOT)},
    )
    assert _md5(out) == _md5(cli)


def test_canonical_bench_engine_is_reference():
    from summicron.render.api import RenderOptions

    assert RenderOptions.canonical_bench(IMAGE, G1_FOCUS_XY).engine == "reference"
