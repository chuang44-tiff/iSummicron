"""``fullSizeRegion`` at the viewer's sizes: viewport-sized and tile-sized requests at every edge and corner
of the frame come back pixel-identical to the source (the zoomed viewer is filled from these crops)."""
from __future__ import annotations

import numpy as np
import pytest
from _s36_helpers import events, wait_for
from PIL import Image
from s36_assets import make_assets

from summicron.gui.bridge import StubBridge, decode_png

H, W = 1500, 2300  # a full-size frame wider than the 2048 px request cap


@pytest.fixture(scope="module")
def held(tmp_path_factory):
    root = make_assets(tmp_path_factory.mktemp("region") / "assets", full=(H, W))
    b = StubBridge(root, time_scale=0.003)
    iid = b.openImage("demo:kitchen")["imageId"]
    j = b.startFullSize({"imageId": iid, "lensId": "35", "focusXY": [0.4, 0.4], "size": "full", "exact": False,
                         "forExport": False})["jobId"]
    assert wait_for(lambda: any(e["type"] == "done" and e["jobId"] == j for e in events(b)), 30)
    src = np.asarray(Image.open(root / "kitchen" / "l35_fp0_full.png").convert("RGB"))
    assert src.shape[:2] == (H, W)
    yield b, j, src
    b._close()


def _crop(b, j, x, y, w, h):
    r = b.fullSizeRegion(j, x, y, w, h)
    assert "url" in r, r
    return decode_png(b._images.get(r["url"][5:-4]))


@pytest.mark.parametrize("w,h", [(1068, 1424), (1898, 1424), (2048, 1500), (512, 384)])
def test_viewport_sized_requests_at_every_corner_and_edge(held, w, h):
    b, j, src = held
    xs = {"left": 0, "mid": (W - w) // 2, "right": W - w}
    ys = {"top": 0, "mid": (H - h) // 2, "bottom": H - h}
    for yn, y in ys.items():
        for xn, x in xs.items():
            crop = _crop(b, j, x, y, w, h)
            assert crop.shape == (h, w, 3), (xn, yn)
            assert np.array_equal(crop, src[y:y + h, x:x + w]), (xn, yn, x, y)


def test_tile_grid_requests_including_the_clipped_last_row_and_column(held):
    b, j, src = held
    ts = 1024
    for ty in range(-(-H // ts)):
        for tx in range(-(-W // ts)):
            w, h = min(ts, W - tx * ts), min(ts, H - ty * ts)
            crop = _crop(b, j, tx * ts, ty * ts, w, h)
            assert np.array_equal(crop, src[ty * ts:ty * ts + h, tx * ts:tx * ts + w]), (tx, ty)


def test_a_box_past_the_edge_is_shifted_never_cropped(held):
    b, j, src = held
    crop = _crop(b, j, W - 10, H - 10, 300, 200)
    assert crop.shape == (200, 300, 3) and np.array_equal(crop, src[H - 200:, W - 300:])
    crop = _crop(b, j, -40, -40, 300, 200)
    assert np.array_equal(crop, src[:200, :300])


def test_one_pixel_boxes_at_the_four_frame_corners(held):
    b, j, src = held
    for x, y in ((0, 0), (W - 1, 0), (0, H - 1), (W - 1, H - 1)):
        assert np.array_equal(_crop(b, j, x, y, 1, 1), src[y:y + 1, x:x + 1])
