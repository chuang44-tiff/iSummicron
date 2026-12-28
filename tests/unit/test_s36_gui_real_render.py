"""Local only, never CI: one real kitchen preview through RealBridge and the real worker pool (W-1)."""
import io
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from _s36_helpers import REPO, events, wait_for
from PIL import Image

pytestmark = pytest.mark.slow
KITCHEN = REPO / "iphoneImage" / "Demo_input.HEIC"


def rss_gib() -> float:
    """Current resident set of this process (``ps``; no extra dependency)."""
    return int(subprocess.check_output(["ps", "-o", "rss=", "-p", str(os.getpid())])) / 2**20


@pytest.mark.skipif(sys.platform != "darwin", reason="HDR tone path needs macOS")
def test_kitchen_preview_through_real_bridge_is_byte_equal_to_render_image(monkeypatch):
    if not (REPO / "summicron" / "gui" / "worker.py").exists():
        pytest.skip("worker.py absent")
    if not KITCHEN.exists():
        pytest.skip("kitchen photo absent")
    from summicron.gui.bridge import RealBridge
    from summicron.render._artifacts import default_tensor_path
    from summicron.render.api import RenderOptions, render_image

    # this pins the CPU engine (the gpu one is compared in test_s54_gui_gpu.py)
    monkeypatch.setenv("ISUMMICRON_GUI_ENGINE", "tiled")
    b = RealBridge()
    try:
        before = rss_gib()
        o = b.openImage(str(KITCHEN))
        after = rss_gib()
        print(f"\nparent RSS before open {before:.3f} GiB, after openImage {after:.3f} GiB")
        assert o["hasDepth"] is True and (o["w"], o["h"]) == (4284, 5712)
        d = b.focusInfo(o["imageId"], 0.40, 0.39)
        assert d["depthM"] and 0.3 < d["depthM"] < 3.0
        jid = b.startPreview({"imageId": o["imageId"], "lensId": "35", "focusXY": [0.40, 0.39]})["jobId"]
        assert wait_for(lambda: any(e["type"] in ("done", "error") for e in events(b)), timeout=300)
        done = next(e for e in events(b, "done") if e["jobId"] == jid)
        got = np.asarray(Image.open(io.BytesIO(b._images.get(done["imageUrl"][5:-4]))).convert("RGB"))
        ref = render_image(RenderOptions(image_path=Path(KITCHEN), tensor_path=default_tensor_path("35"),
                                         focus_xy=(0.40, 0.39), downres=2048, engine="tiled", save=False)).output_u8
        assert got.shape == ref.shape and np.array_equal(got, ref)
        assert done["settings"]["engine"] == "tiled" and done["anchorM"]
        assert not [e for e in events(b, "note") if e["code"] == "other"], events(b, "note")
        print(f"parent RSS after the preview {rss_gib():.3f} GiB")
    finally:
        b._close()


@pytest.mark.skipif(sys.platform != "darwin", reason="HDR tone path needs macOS")
def test_original_url_matches_the_preview_in_shape_and_in_unblurred_tone():
    """W-6 (i)/(ii): the ``originalUrl`` PNG has the preview's shape and orientation, and its tone matches the
    render where nothing is blurred (a window around the focus point, which sits at the in-focus plane).

    Thresholds are working values, not yet calibrated on a measured run: mean |orig - render| over the focus
    window <= 12/255 per channel and the window-mean luma difference <= 6/255. Tune from the first real run."""
    if not KITCHEN.exists():
        pytest.skip("kitchen photo absent")
    from summicron.gui.bridge import RealBridge

    b = RealBridge()
    try:
        o = b.openImage(str(KITCHEN))
        orig = np.asarray(Image.open(io.BytesIO(b._images.get(o["originalUrl"][5:-4]))).convert("RGB"))
        jid = b.startPreview({"imageId": o["imageId"], "lensId": "35", "focusXY": [0.40, 0.39]})["jobId"]
        assert wait_for(lambda: any(e["type"] in ("done", "error") for e in events(b)), timeout=300)
        done = next(e for e in events(b, "done") if e["jobId"] == jid)
        out = np.asarray(Image.open(io.BytesIO(b._images.get(done["imageUrl"][5:-4]))).convert("RGB"))
        assert orig.shape == out.shape                       # same size and same orientation (portrait stays portrait)
        h, w = out.shape[:2]
        cy, cx = int(0.39 * h), int(0.40 * w)
        r = int(0.03 * max(h, w))
        sl = (slice(max(cy - r, 0), cy + r), slice(max(cx - r, 0), cx + r))
        a, c = orig[sl].astype(np.float32), out[sl].astype(np.float32)
        assert np.abs(a - c).mean() <= 12.0
        luma = np.array([0.2126, 0.7152, 0.0722], np.float32)
        assert abs(float((a @ luma).mean() - (c @ luma).mean())) <= 6.0
    finally:
        b._close()
