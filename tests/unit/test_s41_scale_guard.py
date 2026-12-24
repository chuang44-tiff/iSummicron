"""s41: the coarse-tensor size guard (``_scale_guard``) and its sites in convolve."""
from __future__ import annotations

import io

import numpy as np
import pytest

from summicron.render import _scale_guard as sg
from summicron.render import convolve


def test_zoom_below_literal():
    assert sg.ZOOM_BELOW == 0.95


@pytest.mark.parametrize("ref,mx", [(2856, 2713), (2000, 1899), (5712 // 2, 2713)])
def test_max_long_edge_strict(ref, mx):
    assert sg.max_long_edge(ref, 2) == mx
    assert mx / ref < 0.95
    assert (mx + 1) / ref >= 0.95


@pytest.mark.parametrize("ref,m", [(5712, 1), (5712, None), (None, 2), (0, 2),
                                   (float("nan"), 2), (float("inf"), 2), (-5, 2)])
def test_max_long_edge_none_when_not_coarse_or_invalid(ref, m):
    assert sg.max_long_edge(ref, m) is None


def test_boundary_table():
    ok = (2048, 2713)
    bad = (2714, 2856, 5712)
    for n in ok:
        assert sg.refusal(n // 2, n, 2856, 2) is None, n
        assert sg.refusal(n, n // 2, 2856, 2) is None, n   # portrait: long edge is h
    for n in bad:
        assert sg.refusal(n // 2, n, 2856, 2) is not None, n


def test_message_text_exact():
    assert sg.refusal(1500, 2714, 2856, 2) == (
        "lens tensor is a coarse build (pitch x2), correct up to 2713 px long edge; "
        "this render is 2714x1500; use --downres 2048 (or <= 2713), or build a full-pitch "
        "tensor (scripts/build_psf --pitch-mult 1) and pass it with --tensor --engine reference")
    # a small cap lowers the suggested --downres
    assert "use --downres 1899 (or <= 1899)" in sg.refusal(10, 3000, 2000, 2)


@pytest.mark.parametrize("ref", [None, 0, -1, float("nan"), float("inf")])
def test_no_corpus_ref_message_exact_and_never_raises(ref):
    assert sg.refusal(10, 10, ref, 2) == (
        "lens tensor is a coarse build (pitch x2) with no valid corpus_ref_long_edge; "
        "rebuild it with scripts/build_psf --pitch-mult")


def test_full_pitch_never_refused():
    for ref, m in ((5712, 1), (5712, None), (None, 1), (None, None)):
        assert sg.refusal(6000, 9000, ref, m) is None


def _tensor_copy(tmp_path, drop=(), **extra):
    from summicron.render._artifacts import default_tensor_path

    with np.load(default_tensor_path("petzval85"), allow_pickle=False) as z:
        d = {k: z[k] for k in z.files if k not in drop}
    d.update(extra)
    p = tmp_path / "t.npz"
    np.savez(p, **d)
    return p


def test_load_tensor_pitch_mult_needs_corpus_ref(tmp_path):
    p = _tensor_copy(tmp_path, drop=("corpus_ref_long_edge",), pitch_mult=np.array(2, dtype=np.int64))
    with pytest.raises(convolve.TensorValidationError, match="requires corpus_ref_long_edge"):
        convolve.load_tensor(p)


@pytest.mark.parametrize("pm", [np.array(1.9), np.array(0), np.array(-2), np.array([2, 2])])
def test_load_tensor_rejects_bad_pitch_mult(tmp_path, pm):
    with pytest.raises(convolve.TensorValidationError, match="pitch_mult"):
        convolve.load_tensor(_tensor_copy(tmp_path, pitch_mult=pm))


@pytest.mark.parametrize("pm", [1.5, 0, -1, float("nan"), True, np.array([2])])
def test_refusal_rejects_bad_pitch_mult(pm):
    with pytest.raises(ValueError, match="pitch_mult"):
        sg.refusal(10, 10, 2856, pm)


def test_shipped_petzval85_has_key_and_others_do_not():
    from summicron.render._artifacts import default_tensor_path

    t = convolve.load_tensor(default_tensor_path("petzval85"))
    assert t["pitch_mult"] == 2 and t["corpus_ref_long_edge"] == 2856
    for lens in ("35", "50", "petzval35"):
        assert "pitch_mult" not in convolve.load_tensor(default_tensor_path(lens))


def test_render_site_refuses_before_gpu_check(monkeypatch):
    """The render() guard sits before the gpu availability check and any other work."""
    from summicron.render import _engine_gpu

    def boom():
        raise AssertionError("gpu availability checked before the scale guard")

    monkeypatch.setattr(_engine_gpu, "availability", boom)
    tensor = {"kernels": np.full((1, 1, 2, 2), 0.25, np.float32),
              "corpus_ref_long_edge": 2856, "pitch_mult": 2}
    img = np.zeros((10, 2714, 3), np.float32)
    for engine in ("reference", "tiled", "gpu"):
        with pytest.raises(ValueError, match="coarse build"):
            convolve.render(img, tensor, depth_m=np.ones((10, 2714), np.float32), engine=engine)


def test_pipeline_site_refuses_before_depth_and_shuts_down_executor(monkeypatch):
    """Native 5712 px photo + petzval85: refused after load_tensor, before depth; the prefetch executor is shut down."""
    import concurrent.futures as cf
    from pathlib import Path

    from summicron.depth import estimate
    from summicron.render.api import RenderOptions, render_image

    img = Path(__file__).resolve().parents[2] / "iphoneImage" / "Demo_input.HEIC"
    if not img.is_file():
        pytest.skip("kitchen image absent")

    def boom(*a, **k):
        raise AssertionError("depth ran before the scale guard")

    for name in ("extract_lidar_depth", "estimate_depth", "load_depth_model"):
        monkeypatch.setattr(estimate, name, boom)
    made = []

    class Spy(cf.ThreadPoolExecutor):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            self.shutdowns = []
            made.append(self)

        def shutdown(self, wait=True, **k):
            self.shutdowns.append(wait)
            return super().shutdown(wait=wait, **k)

    monkeypatch.setattr(cf, "ThreadPoolExecutor", Spy)
    opts = RenderOptions(image_path=img, lens="petzval85", focus_xy=(0.40, 0.39),
                         hdr_source="macos", tonemap="input-lut")
    with pytest.raises(ValueError) as ei:
        render_image(opts)
    assert "lens tensor is a coarse build (pitch x2), correct up to 2713 px long edge" in str(ei.value)
    if not made:
        pytest.skip("no SDR prefetch executor on this machine (no macOS HDR loader)")
    assert made[0].shutdowns and made[0].shutdowns[0] is False   # shutdown(wait=False) ran on the refusal
