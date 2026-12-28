"""24 MP is the largest supported size: the renderer never upscales a kernel."""
import re

import numpy as np
import pytest
from PIL import Image

from summicron.cli import main as cli_main
from summicron.render import _scale_guard as sg
from summicron.render import convolve
from summicron.render._artifacts import default_tensor_path
from summicron.render.api import RenderOptions, render_image

LINE = ("this render is 8064x6048; 24 MP (5712 x 4284) is the largest supported size, "
        "use --downres 5712")


def test_refusal_boundary_and_text():
    assert sg.refusal(4284, 5712, 5712, 1) is None
    assert sg.refusal(4509, 6012, 5712, 1) is None
    assert sg.refusal(4510, 6013, 5712, 1) is not None
    assert sg.refusal(6048, 8064, 5712, 1) == LINE
    assert sg.refusal(8064, 6048, 5712, None) is not None


@pytest.fixture
def no_depth(monkeypatch):
    from summicron.depth import estimate

    def boom(*a, **k):
        raise AssertionError("depth ran before the size check")

    for name in ("extract_lidar_depth", "estimate_depth", "load_depth_model"):
        monkeypatch.setattr(estimate, name, boom)


def _png(tmp_path):
    path = tmp_path / "wide.png"
    Image.new("RGB", (8064, 16), (90, 90, 90)).save(path)
    return path


def test_cli_and_render_image_refuse_before_depth(tmp_path, capsys, no_depth):
    path = _png(tmp_path)
    want = LINE.replace("8064x6048", "8064x16")
    with pytest.raises(ValueError) as ei:
        render_image(RenderOptions(image_path=path, hdr_source="none", save=False))
    assert str(ei.value) == want
    code = cli_main(["render", "--image", str(path), "--hdr-source", "none",
                     "--out-dir", str(tmp_path / "out")])
    assert code == 2
    assert capsys.readouterr().err.strip() == f"render: {want}"


def test_render_refuses_before_the_guards(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("memory guard ran before the size check")

    monkeypatch.setattr(convolve, "_pixel_guard", boom)
    monkeypatch.setattr(convolve, "_memory_guard", boom)
    tensor = {"kernels": np.full((1, 1, 2, 2), 0.25, np.float32), "corpus_ref_long_edge": 5712}
    img = np.zeros((16, 8064, 3), np.float32)
    with pytest.raises(ValueError, match="largest supported size"):
        convolve.render(img, tensor, depth_m=np.ones((16, 8064), np.float32))


class _Stop(Exception):
    pass


def test_48mp_at_downres_5712_passes_the_guards_with_full_size_kernels(monkeypatch):
    monkeypatch.delenv("ISUMMICRON_MAX_BYTES", raising=False)
    scale = 5712 / 8064
    h, w = round(6048 * scale), round(8064 * scale)     # downres_array's own rounding
    assert (h, w) == (4284, 5712)
    real, seen = convolve._memory_guard, []

    def spy(*a, **k):
        real(*a, **k)
        seen.append(k)
        raise _Stop

    monkeypatch.setattr(convolve, "_memory_guard", spy)
    tensor = convolve.load_tensor(default_tensor_path("35"))
    img = np.zeros((h, w, 3), np.float32)
    with pytest.raises(_Stop):
        convolve.render(img, tensor, depth_m=np.ones((h, w), np.float32), engine="tiled",
                        front_focus=False)
    assert seen[0]["kernel_size"] == tensor["kernels"].shape[-1]   # pix_scale 1: not resampled


def _hint(exc) -> int:
    return int(re.search(r"--downres (\d+)", str(exc)).group(1))


def _accepted(h, w, px):
    s = px / max(h, w)
    return sg.refusal(round(h * s), round(w * s), 5712, 1) is None


_SHIPPED = {"corpus_ref_long_edge": 5712}


@pytest.mark.parametrize("kw", [dict(engine="reference"), dict(engine="tiled"),
                                dict(engine="gpu"), dict(engine="tiled", edge_layers=True),
                                dict(engine="gpu", edge_layers=True)])
def test_pixel_guard_hint_is_accepted_by_the_size_check(monkeypatch, kw):
    monkeypatch.delenv("ISUMMICRON_MAX_BYTES", raising=False)
    # 6012 x 6012 passes the size check and is over the pixel limit.
    for h, w in ((6012, 6012), (6048, 8064)):
        with pytest.raises(RuntimeError) as ei, convolve._hint_limit(_SHIPPED):
            convolve._pixel_guard(h, w, 11, **kw)
        assert _hint(ei.value) <= 5712 and _accepted(h, w, _hint(ei.value))


def test_memory_guard_hint_is_accepted_by_the_size_check(monkeypatch):
    monkeypatch.setenv("ISUMMICRON_MAX_BYTES", str(int(
        convolve._estimate_peak_bytes(5900, 5900, 11, engine="tiled") - 1)))
    with pytest.raises(convolve.MemoryBudgetError) as ei, convolve._hint_limit(_SHIPPED):
        convolve._memory_guard(5900, 5900, 11, engine="tiled")
    assert ei.value.suggested_downres == _hint(ei.value) <= 5712


def test_render_applies_the_hint_limit(monkeypatch):
    # memory must not be the smaller limit here: under the default budget a
    # 5712 px square does not fit, and the hint would not show the size limit
    monkeypatch.setenv("ISUMMICRON_MAX_BYTES", str(64 * 2**30))
    tensor = convolve.load_tensor(default_tensor_path("35"))
    img = np.zeros((6012, 6012, 3), np.float32)
    with pytest.raises(RuntimeError, match="Image too large") as ei:
        convolve.render(img, tensor, depth_m=np.ones((6012, 6012), np.float32))
    assert _hint(ei.value) == 5712
    assert convolve._HINT_LIMIT.get() is None


def test_other_references_are_left_alone():
    assert sg.refusal(150, 100, 100, 1) is None


def test_bokeh_lab_works_at_the_largest_supported_size(tmp_path, monkeypatch):
    from _s36_helpers import FakePool, events, make_real, wait_for

    from summicron.gui import _core

    assert _core.supported_size(8064, 6048) == (5712, 4284, 5712)
    assert _core.supported_size(5712, 4284) == (5712, 4284, None)
    monkeypatch.setattr(_core, "physical_memory_bytes", lambda: 64 * 2**30)
    b, pool, opened = make_real(tmp_path, monkeypatch, pool=FakePool(shape=(6048, 8064)),
                                size=(6048, 8064))
    assert (opened["w"], opened["h"]) == (5712, 4284)
    for size in ("full", "auto"):
        job = b.startFullSize({"imageId": opened["imageId"], "lensId": "35",
                               "focusXY": [0.4, 0.4], "size": size})["jobId"]
        wait_for(lambda: any(e.get("jobId") == job for e in events(b, "done")), 60)
        done = [e for e in events(b, "done") if e["jobId"] == job][0]
        assert pool.reqs[-1]["downres"] == 5712
        assert (done["w"], done["scale"], done["reducedBy"]) == (5712, 1.0, None)
