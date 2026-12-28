"""Local only, needs mlx on Apple silicon: one real 2048 px gpu render per shipped lens through RealBridge and
the real worker pool, against ``render_image(engine="gpu")`` (``ISUMMICRON_REQUIRE_GPU=1`` turns a missing
engine into a failure)."""
import os
import sys
from pathlib import Path

import numpy as np
import pytest
from _s36_helpers import REPO, events, wait_for

pytestmark = [pytest.mark.gpu, pytest.mark.slow,
              pytest.mark.skipif(sys.platform != "darwin", reason="HDR tone path needs macOS")]
KITCHEN = REPO / "iphoneImage" / "Demo_input.HEIC"


def _need_gpu():
    from summicron.render import _engine_gpu
    reason = _engine_gpu.availability()
    if reason is not None:
        if os.environ.get("ISUMMICRON_REQUIRE_GPU") == "1":
            pytest.fail(f"ISUMMICRON_REQUIRE_GPU=1 but the gpu engine is unavailable: {reason}")
        pytest.skip(f"gpu engine unavailable on this machine: {reason}")


@pytest.mark.parametrize("lens", ["35", "50", "petzval85"])
def test_a_preview_renders_on_the_gpu_and_equals_render_image(lens, monkeypatch):
    _need_gpu()
    from summicron.gui.bridge import ENGINE_ENV, RealBridge, decode_png
    from summicron.render._artifacts import default_tensor_path
    from summicron.render.api import RenderOptions, render_image

    monkeypatch.delenv(ENGINE_ENV, raising=False)
    b = RealBridge()
    try:
        o = b.openImage(str(KITCHEN))
        jid = b.startPreview({"imageId": o["imageId"], "lensId": lens, "focusXY": [0.40, 0.39]})["jobId"]
        assert wait_for(lambda: any(e["type"] in ("done", "error") for e in events(b)), timeout=600)
        assert not events(b, "error"), events(b, "error")
        done = next(e for e in events(b, "done") if e["jobId"] == jid)
        assert done["settings"]["engine"] == "gpu" and "engineReason" not in done["settings"], done["settings"]
        assert {e.get("engine") for e in events(b, "progress")} == {"gpu"}
        assert done["unmapped"] == 0 and not [e for e in events(b, "note") if e["code"] == "other"]
        got = decode_png(b._images.get(done["imageUrl"][5:-4]))
    finally:
        b._close()
    ref = render_image(RenderOptions(image_path=Path(KITCHEN), tensor_path=default_tensor_path(lens),
                                     focus_xy=(0.40, 0.39), downres=2048, engine="gpu", save=False)).output_u8
    assert got.shape == ref.shape and max(got.shape[:2]) == 2048
    diff = np.abs(got.astype(np.int16) - ref.astype(np.int16))
    print(f"\n{lens}: max diff {diff.max()}, values that differ {int((diff > 0).sum())}")
    assert diff.max() <= 1


def test_a_failed_gpu_render_falls_back_in_the_same_child(monkeypatch):
    _need_gpu()
    from summicron.gui.bridge import ENGINE_ENV, RealBridge, decode_png
    from summicron.gui.worker import RenderPool
    from summicron.render._artifacts import default_tensor_path
    from summicron.render.api import RenderOptions, render_image

    monkeypatch.delenv(ENGINE_ENV, raising=False)
    pool = RenderPool(job_fn="_s54_jobs:fails_after_a_gpu_render")
    b = RealBridge(pool=pool)
    try:
        o = b.openImage(str(KITCHEN))
        pid = pool.pid
        jid = b.startPreview({"imageId": o["imageId"], "lensId": "35", "focusXY": [0.40, 0.39]})["jobId"]
        assert wait_for(lambda: any(e["type"] in ("done", "error") for e in events(b)), timeout=600)
        assert not events(b, "error"), events(b, "error")
        done = next(e for e in events(b, "done") if e["jobId"] == jid)
        assert (done["settings"]["engine"], done["settings"]["engineReason"]) == ("tiled", "gpu-error")
        assert pool.pid == pid and done["unmapped"] == 0
        notes = [e["code"] for e in events(b, "note")]
        assert len(notes) == len(set(notes)) and "other" not in notes, notes
        got = decode_png(b._images.get(done["imageUrl"][5:-4]))
    finally:
        b._close()
    ref = render_image(RenderOptions(image_path=Path(KITCHEN), tensor_path=default_tensor_path("35"),
                                     focus_xy=(0.40, 0.39), downres=2048, engine="tiled", save=False)).output_u8
    diff = np.abs(got.astype(np.int16) - ref.astype(np.int16))
    print(f"\nfallback: max diff {diff.max()}, values that differ {int((diff > 0).sum())}")
    assert got.shape == ref.shape and diff.max() <= 1
